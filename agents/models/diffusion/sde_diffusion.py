import os
import torch
import hydra
from omegaconf import DictConfig
import logging
import wandb
from tqdm import tqdm
import torch.nn as nn
from matplotlib.backend_bases import MouseEvent
from typing import Optional
import torch.nn as nn
import numpy as np
import torch.functional as F
from .utils import (Losses)

class SDEDiffusion(nn.Module):
    def __init__(
            self,
            state_dim: int,
            action_dim: int,
            loss_type: str,
            n_timesteps: int,
            model: DictConfig,
            P_mean: float = -1.2,
            P_std: float = 1.2,
            sigma_data: float = 0.5,
            sigma_min: float = 0.002,
            sigma_max: float = 80.0,
            predict_epsilon: bool = True,
            device: str = 'cuda',
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.device = device
        self.loss_fn = Losses[loss_type]()
        self.model = hydra.utils.instantiate(model)
        self.predict_epsilon = predict_epsilon
        self.n_timesteps = n_timesteps
        self.min_action = None
        self.max_action = None 

    def forward(self, x, sigma, state, goal):

        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32)

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        # Apply conditioning and scaling
        x_in = c_in * x
        # Pass through model with noise level conditioning
        
        F_x = self.model(x_in, c_noise.flatten(), state, goal=None)
        D_x = c_skip * x + c_out * F_x
        return D_x

    def p_losses(self, actions, state, augment_pipe=None, sigma_min=0.02, sigma_max=100, predict_epsilon=True, t=None):
        
        
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        # SFBD approach to noise level sampling
        # The original define x_start = actions - initial action sample
        rnd_normal = torch.randn([actions.shape[0], 1, 1], device=actions.device)
        # Creating noise level sigma?
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        # SFBD weighting formula
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y = actions
        # Creating noisy action by multiplying with noise level sigma
        n = torch.randn_like(y) * sigma # add noise
        # print(f"n is: {n}")
        D_yn = self(y + n, sigma, state, goal=None)  # Denoiser output
        # loss = weight * ((D_yn - y) ** 2)
        predict_epsilon = False
        if predict_epsilon:
            # Model predicts noise (n)
            target = n
            loss = ((D_yn - target) ** 2) * weight
        else:
            # Model predicts clean data (y) - standard SFBD approach
            target = y
            loss = ((D_yn - target) ** 2) * weight
        return loss.mean()

    def loss(self, x: torch.Tensor, state: torch.Tensor, goal: Optional[torch.Tensor] = None):
        '''
        Computes the batch loss for the diffusion model
        '''
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        return self.p_losses(actions=x, state=state, predict_epsilon=self.predict_epsilon, t=t)

    def get_params(self):
        '''
        Helper method to get all model parameters
        '''
        return self.model.get_params()

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)
    


