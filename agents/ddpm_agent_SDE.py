import os
import time
from collections import deque
from typing import Optional
import logging
import copy
import json
import pickle
import hydra
import psutil
import glob
import numpy as np
import torch
import wandb
from omegaconf import DictConfig
from tqdm import tqdm
from agents.base_agent import BaseAgent
from agents.models.diffusion.ema import ExponentialMovingAverage
from numpy.random import Generator, PCG64

log = logging.getLogger(__name__)
class DiffusionSDE(BaseAgent):
    def __init__(
            self,
            model: DictConfig,
            optimization: DictConfig,
            trainset: DictConfig,
            valset: DictConfig,
            train_batch_size,
            val_batch_size,
            num_workers,
            device: str,
            epoch: int,
            scale_data,
            goal_window_size: int,
            window_size: int,
            eval_every_n_epochs: int = 50,
            sigma_min: float = 0.002,
            sigma_max: float = 80.0,
            rho: float = 7,
            S_churn: float = 0,
            S_min: float = 0,
            S_max: float = float('inf'),  # Effectively infinity
            S_noise: float = 1,
            num_steps: int = 18,
            base_sigma: float = 1.0,
            use_ema: bool = True,
            decay: float = 0.995,
            goal_conditioned: bool = False,
            update_ema_every_n_steps: int = 10,
    ):
        super().__init__(model, trainset=trainset, valset=valset, train_batch_size=train_batch_size,
                    val_batch_size=val_batch_size, num_workers=num_workers, device=device,
                    epoch=epoch, scale_data=scale_data, eval_every_n_epochs=eval_every_n_epochs)
    
        self.eval_model_name = "eval_best_ddpm.pth"
        self.last_model_name = "last_ddpm.pth"

        # here all the parameters required for the GPT variant
        self.goal_window_size = goal_window_size
        self.window_size = window_size
        self.goal_condition = goal_conditioned

        #Constructing network
        self.model = hydra.utils.instantiate(model)
        # Define the bounds for the sampler class
        self.model.min_action = torch.from_numpy(self.scaler.y_bounds[0, :]).to(self.device)
        self.model.max_action = torch.from_numpy(self.scaler.y_bounds[1, :]).to(self.device)
        self.model.train().requires_grad_(True).to(self.device)
        self.optimizer = hydra.utils.instantiate(
            optimization, params=self.model.parameters()
        )

        #Setup EMA
        self.steps = 0
        self.ema_helper = ExponentialMovingAverage(self.model.get_params(), decay, self.device)
        self.use_ema = use_ema
        # self.discount = discount
        self.decay = decay
        self.update_ema_every_n_steps = update_ema_every_n_steps
        # Store SDE-specific parameters
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.S_churn = S_churn
        self.S_min = S_min
        self.S_max = S_max
        self.S_noise = S_noise
        self.num_steps = num_steps
        self.base_sigma = base_sigma
        self.obs_context = deque(maxlen=self.window_size)
        self.goal_context = deque(maxlen=self.goal_window_size)

    def train_agent(self):
        best_test_mse = 1e10
        loss_log = {
            'epoch': [],
            'train_loss': [],
            'val_loss': []
        }
        for num_epoch in tqdm(range(self.epoch)):
            epoch_loss = 0.0
            batch_count = 0
            if not (num_epoch+1) % self.eval_every_n_epochs:
                test_mse = []

                # Loop for validation
                for data in self.test_dataloader:
                    if self.goal_condition:
                        state, action, mask, goal = data
                        mean_mse = self.evaluate(state, action, goal)
                    else:
                        state, action, mask = data
                        mean_mse = self.evaluate(state, action)

                    test_mse.append(mean_mse)

                avrg_test_mse = sum(test_mse) / len(test_mse)
                log.info("Epoch {}: Mean test mse is {}".format(num_epoch, avrg_test_mse))
                # Store validation loss to log
                loss_log['epoch'].append(num_epoch)
                loss_log['val_loss'].append(avrg_test_mse)
                if avrg_test_mse < best_test_mse:
                    best_test_mse = avrg_test_mse
                    self.store_model_weights(self.working_dir, sv_name=self.eval_model_name)

                    wandb.log(
                        {
                            "best_model_epochs": num_epoch
                        }
                    )

                    log.info('New best test loss. Stored weights have been updated!')

            train_loss = [] 
            for data in self.train_dataloader:
                state, action, mask = data
                batch_loss = self.train_step(actions=action, state=state)

                train_loss.append(batch_loss)
                epoch_loss += batch_loss
                batch_count += 1
                wandb.log({"train/loss": batch_loss, "epoch": num_epoch})
        
            # Calculate and log average epoch loss
            avg_epoch_loss = epoch_loss / batch_count
            log.info(f"Epoch {num_epoch}: Average loss {avg_epoch_loss:.6f}")

            # Store training loss to log
            loss_log['epoch'].append(num_epoch)
            loss_log['train_loss'].append(avg_epoch_loss)
            # Save the log every eval_every_n_epochs epochs
            if num_epoch % self.eval_every_n_epochs == 0 or num_epoch == self.epoch - 1:
                self._export_loss_log(loss_log)
        self._export_loss_log(loss_log)
        self.store_model_weights(self.working_dir, sv_name=self.last_model_name)
        log.info("Training done!")

    def train_step(self, state=torch.Tensor, actions=torch.Tensor, goal=None):
        self.model.train()
        state = self.scaler.scale_input(state)
        actions = self.scaler.scale_output(actions)

        # state = state.to(self.device)
        # actions = actions.to(self.device) 

        loss_fn = self.model.loss(actions, state, goal)
        # Before the backward pass, zero all the network gradients
        self.optimizer.zero_grad()
        # Backward pass: compute gradient of the loss with respect to parameters
        loss_fn.backward()
        # Calling the step function to update the parameters
        self.optimizer.step()

        self.steps += 1

       # update the ema model
        if self.steps % self.update_ema_every_n_steps == 0:
            self.ema_helper.update(self.model.parameters())

        # Return a float, not the tensor: the tensor keeps the batch's autograd graph alive,
        # and train_agent accumulates it into loss_log for the whole run (memory leak)
        return loss_fn.item()


    def reset(self):
        """ Resets the context of the model."""
        self.obs_context.clear()

    @torch.no_grad()
    def evaluate(
            self, state: torch.tensor, action: torch.tensor, goal: Optional[torch.Tensor] = None
    ) -> float:

        # scale data if necessarry, otherwise the scaler will return unchanged values
        state = self.scaler.scale_input(state)
        action = self.scaler.scale_output(action)

        if goal is not None:
            goal = self.scaler.scale_input(goal)

        total_mse = 0.0
        # use the EMA model variant
        if self.use_ema:
            self.ema_helper.store(self.model.parameters())
            self.ema_helper.copy_to(self.model.parameters())

        self.model.eval()

        # Compute the loss.
        loss = self.model.loss(x=action, state=state, goal=goal)

        # model_pred = self.model(state, goal)
        # mse = nn.functional.mse_loss(model_pred, action, reduction="none")

        total_mse += loss.mean().item()

        # restore the previous model parameters
        if self.use_ema:
            self.ema_helper.restore(self.model.parameters())
        return total_mse
    
    @torch.no_grad()
    def sde_sampler(self, state=None, goal=None, shape=None, num_steps=18, min_action=None, max_action=None):
        """SDE-based sampling method adapted from EDM sampler"""
        
        self.model.eval()
        if shape is None:
            shape = (1, self.model.action_dim)
        # Adjust noise levels
        sigma_min = max(self.sigma_min, self.model.sigma_min)
        sigma_max = min(self.sigma_max, self.model.sigma_max)
        latents = torch.randn(shape, device=self.device)

        # Time step discretization
        step_indices = torch.arange(num_steps, dtype=torch.float64, device=self.device)
        t_steps = (sigma_max**(1/self.rho) + step_indices/(num_steps-1) * 
                (sigma_min**(1/self.rho) - sigma_max**(1/self.rho)))**self.rho
        t_steps = torch.cat([self.model.round_sigma(t_steps), torch.zeros_like(t_steps[:1])]) # t_N = 0

        x_next = latents.to(torch.float64) * t_steps[0]
        # Main sampling loop
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_cur = x_next
            
            # Increase noise temporarily
            gamma = min(self.S_churn/num_steps, np.sqrt(2)-1) if self.S_min <= t_cur <= self.S_max else 0
            t_hat = self.model.round_sigma(t_cur + gamma * t_cur)
            x_hat = x_cur + (t_hat**2 - t_cur**2).sqrt() * self.S_noise * torch.randn_like(x_cur)
            
            # Euler step
            denoised = self.model(x_hat, t_hat, state, goal).to(torch.float64)
            d_cur = (x_hat - denoised) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur
            
            # Apply 2nd order correction
            if i < num_steps - 1:
                denoised = self.model(x_next, t_next, state, goal).to(torch.float64)
                d_prime = (x_next - denoised) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
        x_next = torch.clamp(x_next, min_action, max_action)
        return x_next
    
    @torch.no_grad()
    def sde_sampler_denoise(self, noisy_actions, state=None, goal=None, base_sigma=0.002,
        num_steps=25, sigma_min=0.001, sigma_max=80, rho=7,
        S_churn=0, S_min=0, S_max=float('inf'), S_noise=1
        , min_action=None, max_action=None
        , sigma_scaling="legacy", axis=None
    ):
        """
        sigma_scaling: how base_sigma (noise std in raw action units) is mapped to the
            normalised action space the diffusion model runs in.
            "legacy": (sigma - action_mean) / action_std, averaged over axes (original code).
                      Subtracting the mean is wrong for a noise std; when sigma is small
                      relative to the mean action (human data) it goes negative and the
                      sampler runs zero denoising steps.
            "std":    sigma / action_std (noise std scales by the std only).
        axis: with "std", use the std of this action axis only (per-axis denoising);
            None averages sigma / std over all axes.
        """
        min_action = self.model.min_action if min_action is None else min_action
        max_action = self.model.max_action if max_action is None else max_action
        """SDE-based sampling method adapted from EDM sampler"""
        if isinstance(noisy_actions, np.ndarray):
            noisy_actions = torch.from_numpy(noisy_actions).float()
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state).float()
        
        # Add batch dimension if missing
        if len(noisy_actions.shape) == 1:
            noisy_actions = noisy_actions.unsqueeze(0)

        if state is not None and len(state.shape) == 1:
            state = state.unsqueeze(0)
        # Scale the inputs - Need to check if it's necessary
        state = self.scaler.scale_input(state)  # Scale state
        noisy_actions = self.scaler.scale_output(noisy_actions)  # Scale actions  
        
        if sigma_scaling == "std":
            # A noise std scales by the action std only: (x + sigma*eps - mu) / s = x_n + (sigma / s) * eps
            action_std = self.scaler.y_std if self.scaler.scale_data else torch.ones(self.model.action_dim)
            if axis is not None:
                base_sigma = (base_sigma / action_std[axis]).item()
            else:
                base_sigma = (base_sigma / action_std).mean().item()
        elif sigma_scaling == "legacy":
            # Create a tensor with base_sigma value
            base_sigma_tensor = torch.ones(1, self.model.action_dim) * base_sigma
            base_sigma_scaled_tensor = self.scaler.scale_output(base_sigma_tensor)
            # Take the mean across dimensions (they should all be similar)
            base_sigma_scaled = base_sigma_scaled_tensor.mean().item()
            base_sigma = base_sigma_scaled
        else:
            raise ValueError(f"sigma_scaling must be 'legacy' or 'std', got {sigma_scaling!r}")
        device = next(self.model.parameters()).device

        sigma_min = max(sigma_min, self.model.sigma_min)
        sigma_max = min(sigma_max, self.model.sigma_max)

        # Time step discretization
        step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
        t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        
        # Find where to start in the noise schedule based on base_sigma
        t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])
        i = torch.nonzero(t_steps >= base_sigma, as_tuple=False).max().item()    
        t_steps = t_steps[i:]
        t_steps[0] = base_sigma
        
        num_steps = len(t_steps) - 1
    
        x_next = noisy_actions.to(device)
        state = state.to(device)

        # Main sampling loop
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_cur = x_next
            
            # Increase noise temporarily
            gamma = min(S_churn/num_steps, np.sqrt(2)-1) if S_min <= t_cur <= S_max else 0
            t_hat = self.model.round_sigma(t_cur + gamma * t_cur)
            x_hat = x_cur + (t_hat**2 - t_cur**2).sqrt() * S_noise * torch.randn_like(x_cur)

            # Euler step
            denoised = self.model(x_hat, t_hat, state, goal).to(torch.float64)
            d_cur = (x_hat - denoised) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur
            
            # Apply 2nd order correction
            if i < num_steps - 1:
                denoised = self.model(x_next, t_next, state, goal).to(torch.float64)
                d_prime = (x_next - denoised) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

        # x_next = torch.clamp(x_next, min_action, max_action)
        x_next = self.scaler.inverse_scale_output(x_next)
        return x_next

    @torch.no_grad()
    def predict(self, state: np.ndarray, goal: Optional[np.ndarray] = None, extra_args=None) -> np.ndarray:
        state = torch.from_numpy(state).float().to(self.device).unsqueeze(0)
        state = self.scaler.scale_input(state)
        
        if goal is not None:
            goal = self.scaler.scale_input(goal)
        
        if self.use_ema:
            self.ema_helper.store(self.model.parameters())
            self.ema_helper.copy_to(self.model.parameters())
        
        self.model.eval()
        
        # Use SDE sampler for prediction
        model_pred = self.sde_sampler(
            state, 
            goal,
            shape=(1, self.model.action_dim),
            num_steps=self.num_steps,
            min_action=self.model.min_action,
            max_action=self.model.max_action,
        )
        
        # Restore original model if using EMA
        if self.use_ema:
            self.ema_helper.restore(self.model.parameters())
        
        # Scale back to original range
        model_pred = self.scaler.inverse_scale_output(model_pred)
        # test_scale = self.scaler.scale_output(model_pred)
        if len(model_pred.size()) == 3:
            model_pred = model_pred[0]
        return model_pred.cpu().numpy()
        
    @torch.no_grad()
    def predict_with_noise(self, state: np.ndarray, fixed_sigma: float, rng, goal: Optional[np.ndarray] = None, extra_args=None) -> np.ndarray:
        state = torch.from_numpy(state).float().to(self.device).unsqueeze(0)
        state = self.scaler.scale_input(state)
        
        if goal is not None:
            goal = self.scaler.scale_input(goal)
        
        if self.use_ema:
            self.ema_helper.store(self.model.parameters())
            self.ema_helper.copy_to(self.model.parameters())
        
        self.model.eval()
        
        # Use SDE sampler for prediction
        model_pred = self.sde_sampler(
            state, 
            goal,
            shape=(1, self.model.action_dim),
            num_steps=self.num_steps,
            min_action=self.model.min_action,
            max_action=self.model.max_action,
        )
        
        # Restore original model if using EMA
        if self.use_ema:
            self.ema_helper.restore(self.model.parameters())
            
        model_pred_numpy = self.add_noise_to_action_SDE_v2(model_pred, fixed_sigma, rng)
        

        # Convert back to tensor for scaling
        model_pred = torch.from_numpy(model_pred_numpy).float().to(self.device)
        # Scale back to original range
        model_pred = self.scaler.inverse_scale_output(model_pred)
        if len(model_pred.size()) == 3:
            model_pred = model_pred[0]
        return model_pred.cpu().numpy()
    

    @torch.no_grad()
    def predict_with_denoise(self, state: np.ndarray, denoiser, fixed_sigma: float, goal: Optional[np.ndarray] = None, extra_args=None) -> np.ndarray:
        state = torch.from_numpy(state).float().to(self.device).unsqueeze(0)
        state = self.scaler.scale_input(state)
        
        if goal is not None:
            goal = self.scaler.scale_input(goal)
        
        if self.use_ema:
            self.ema_helper.store(self.model.parameters())
            self.ema_helper.copy_to(self.model.parameters())
        
        self.model.eval()
        
        # Use SDE sampler for prediction
        model_pred = self.sde_sampler(
            state, 
            goal,
            shape=(1, self.model.action_dim),
            num_steps=self.num_steps,
            min_action=self.model.min_action,
            max_action=self.model.max_action,
        )
        # Restore original model if using EMA
        if self.use_ema:
            self.ema_helper.restore(self.model.parameters())

        # # Denoising step, keep y and z unchanged
        yz_component = model_pred[0, 1:3].clone()
        denoised_pred = denoiser.sde_sampler_denoise(
            noisy_actions=model_pred, 
            state=state, 
            goal=goal, 
            base_sigma=fixed_sigma
        )
        denoised_pred[0, 1:3] = yz_component

        # Scale back to original range
        model_pred = self.scaler.inverse_scale_output(model_pred)
        denoised_pred = self.scaler.inverse_scale_output(denoised_pred)
        if len(denoised_pred.size()) == 3:
            denoised_pred = denoised_pred[0]
        return denoised_pred.cpu().numpy()

    @torch.no_grad()
    def denoise_only(self, noisy_action, state: np.ndarray, denoiser, fixed_sigma: float, goal: Optional[np.ndarray] = None, extra_args=None) -> np.ndarray:
        state = torch.from_numpy(state).float().to(self.device).unsqueeze(0)
        state = self.scaler.scale_input(state)
        

        if isinstance(noisy_action, np.ndarray):
            noisy_action = torch.from_numpy(noisy_action).float().to(self.device)
        noisy_action = self.scaler.scale_output(noisy_action)

        if goal is not None:
            goal = self.scaler.scale_input(goal)
        
        if self.use_ema:
            self.ema_helper.store(self.model.parameters())
            self.ema_helper.copy_to(self.model.parameters())
        
        self.model.eval()
        
        # Restore original model if using EMA
        if self.use_ema:
            self.ema_helper.restore(self.model.parameters())

        # Denoising step, keep y and z unchanged
        yz_component = noisy_action[0, 1:3].clone()
        denoised_pred = denoiser.sde_sampler_denoise(
            noisy_actions=noisy_action, 
            state=state, 
            goal=goal, 
            base_sigma=fixed_sigma
        )
        denoised_pred[0, 1:3] = yz_component

        # Scale back to original range
        denoised_pred = self.scaler.inverse_scale_output(denoised_pred)
        if len(denoised_pred.size()) == 3:
            denoised_pred = denoised_pred[0]
        return denoised_pred.cpu().numpy()

    def add_noise_to_action_SDE_v2(self, pred_action, fixed_sigma, rng):
        if isinstance(pred_action, torch.Tensor):
            pred_action = pred_action.cpu().numpy()

        action_copy = pred_action.copy()
        
        action = action_copy[0]
        
        # Create noise vector (same shape as action)
        noise = np.zeros_like(action)
        
        # Add noise ONLY to x-axis (first dimension)
        noise[0] = rng.normal(0, fixed_sigma)
        
        # Add noise directly to the original action
        noisy_action = action + noise
        
        return noisy_action.reshape(1, 3)
    
    @torch.no_grad()
    def validate(self):
        self.model.eval()
        val_losses = []
        
        if self.use_ema:
            self.ema_helper.store(self.model.parameters())
            self.ema_helper.copy_to(self.model.parameters())
            
        for data in self.test_dataloader:
            state, action, mask = data
            
            state = self.scaler.scale_input(state).to(self.device)
            action = self.scaler.scale_output(action).to(self.device)
            
            loss = self.model.loss(action, state)
            val_losses.append(loss.item())
            
        if self.use_ema:
            self.ema_helper.restore(self.model.parameters())
            
        return sum(val_losses) / len(val_losses)
    
    def _export_loss_log(self, loss_log):
        """Export loss log to file"""
        export_path = os.path.join(self.working_dir, 'loss_log')
        os.makedirs(export_path, exist_ok=True)
        
        np.save(os.path.join(export_path, 'loss_log.npy'), loss_log)
        
        with open(os.path.join(export_path, 'train_loss.txt'), 'w') as f:
            for epoch, loss in zip(loss_log['epoch'], loss_log['train_loss']):
                f.write(f"{epoch},{loss}\n")
                
        if loss_log['val_loss']:
            with open(os.path.join(export_path, 'val_loss.txt'), 'w') as f:
                for i, epoch in enumerate(loss_log['epoch']):
                    if i < len(loss_log['val_loss']):
                        f.write(f"{epoch},{loss_log['val_loss'][i]}\n")

    def load_pretrained_model(self, weights_path: str, sv_name=None, **kwargs) -> None:
        """
        Method to load a pretrained model weights inside self.model
        """
        # self.model.load_state_dict(torch.load(os.path.join(weights_path, "model_state_dict.pth")))
        self.model.load_state_dict(torch.load(os.path.join(weights_path, sv_name), map_location=self.device))
        self.ema_helper = ExponentialMovingAverage(self.model.get_params(), self.decay, self.device)
        log.info('Loaded pre-trained model parameters')
      
    def store_model_weights(self, store_path: str, sv_name=None) -> None:
        """
        Store the model weights inside the store path as model_weights.pth
        """
        if self.use_ema:
            self.ema_helper.store(self.model.parameters())
            self.ema_helper.copy_to(self.model.parameters())
        torch.save(self.model.state_dict(), os.path.join(store_path, sv_name))
        if self.use_ema:
            self.ema_helper.restore(self.model.parameters())
        torch.save(self.model.state_dict(), os.path.join(store_path, "non_ema_model_state_dict.pth"))
