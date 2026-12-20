import logging
import multiprocessing as mp
import os
import random

import numpy as np
import torch
import wandb
import glob
import pickle
from environments.d3il.envs.gym_pushing_env.gym_pushing.envs.pushing import Block_Push_Env
from environments.dataset.geo_transform import quat2euler 
from agents.utils.sim_path import sim_framework_path
from simulation.base_sim import BaseSim
D3IL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root

log = logging.getLogger(__name__)


train_contexts = np.load(sim_framework_path("environments/dataset/data/pushing/train_contexts.pkl"),
                         allow_pickle=True)

test_contexts = np.load(sim_framework_path("environments/dataset/data/pushing/test_contexts.pkl"),
                        allow_pickle=True)


def assign_process_to_cpu(pid, cpus):
    os.sched_setaffinity(pid, cpus)


class Pushing_Sim(BaseSim):
    def __init__(
            self,
            seed: int,
            device: str,
            render: bool,
            n_cores: int = 1,
            n_contexts: int = 30,
            n_trajectories_per_context: int = 1,
    ):
        super().__init__(seed, device, render, n_cores)

        self.n_contexts = n_contexts
        self.n_trajectories_per_context = n_trajectories_per_context

    def eval_agent(self, agent, contexts, n_trajectories, mode_encoding, successes, mean_distance, pid, cpu_set):

        print(os.getpid(), cpu_set)
        assign_process_to_cpu(os.getpid(), cpu_set)

        env = Block_Push_Env(render=self.render)
        env.start()

        random.seed(pid)
        torch.manual_seed(pid)
        np.random.seed(pid)

        for context in contexts:
            for i in range(n_trajectories):

                agent.reset()

                print(f'Context {context} Rollout {i}')
                # training contexts
                # env.manager.set_index(context)
                obs = env.reset(random=False, context=test_contexts[context])
                # test contexts
                # test_context = env.manager.sample()
                # obs = env.reset(random=False, context=test_context)

                pred_action = env.robot_state()
                fixed_z = pred_action[2:]
                done = False

                while not done:

                    obs = np.concatenate((pred_action[:2], obs))

                    pred_action = agent.predict(obs)
                    pred_action = pred_action[0] + obs[:2]

                    pred_action = np.concatenate((pred_action, fixed_z, [0, 1, 0, 0]), axis=0)

                    obs, reward, done, info = env.step(pred_action)

                mode_encoding[context, i] = torch.tensor(info['mode'])
                successes[context, i] = torch.tensor(info['success'])
                mean_distance[context, i] = torch.tensor(info['mean_distance'])

    ################################
    # we use multi-process for the simulation
    # n_contexts: the number of different contexts of environment
    # n_trajectories_per_context: test each context for n times, this is mostly used for multi-modal data
    # n_cores: the number of cores used for simulation
    ###############################
    def test_agent(self, agent):

        log.info('Starting trained model evaluation')

        mode_encoding = torch.zeros([self.n_contexts, self.n_trajectories_per_context]).share_memory_()
        successes = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()
        mean_distance = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()

        contexts = np.arange(self.n_contexts)

        workload = self.n_contexts // self.n_cores

        num_cpu = mp.cpu_count()
        cpu_set = list(range(num_cpu))

        # start = self.seed * 20
        # end = start + 20
        #
        # cpu_set = cpu_set[start:end]
        print("there are cpus: ", num_cpu)

        ctx = mp.get_context('spawn')

        p_list = []
        if self.n_cores > 1:
            for i in range(self.n_cores):
                p = ctx.Process(
                    target=self.eval_agent,
                    kwargs={
                        "agent": agent,
                        "contexts": contexts[i * workload:(i + 1) * workload],
                        "n_trajectories": self.n_trajectories_per_context,
                        "mode_encoding": mode_encoding,
                        "successes": successes,
                        "mean_distance": mean_distance,
                        "pid": i,
                        "cpu_set": set(cpu_set[i:i + 1])
                    },
                )
                print("Start {}".format(i))
                p.start()
                p_list.append(p)
            [p.join() for p in p_list]

        else:
            self.eval_agent(agent, contexts, self.n_trajectories_per_context, mode_encoding, successes, mean_distance, 0, set([0]))

        n_modes = 4

        success_rate = torch.mean(successes).item()
        mode_probs = torch.zeros([self.n_contexts, n_modes])
        if n_modes == 1:
            for c in range(self.n_contexts):
                mode_probs[c, :] = torch.tensor(
                    [sum(mode_encoding[c, successes[c, :] == 1] == 0) / self.n_trajectories_per_context])

        elif n_modes == 2:
            for c in range(self.n_contexts):
                mode_probs[c, :] = torch.tensor(
                    [sum(mode_encoding[c, successes[c, :] == 1] == 0) / self.n_trajectories_per_context,
                     sum(mode_encoding[c, successes[c, :] == 1] == 1) / self.n_trajectories_per_context])

        elif n_modes == 4:
            for c in range(self.n_contexts):
                mode_probs[c, :] = torch.tensor(
                    [sum(mode_encoding[c, successes[c, :] == 1] == 0) / self.n_trajectories_per_context,
                     sum(mode_encoding[c, successes[c, :] == 1] == 1) / self.n_trajectories_per_context,
                     sum(mode_encoding[c, successes[c, :] == 1] == 2) / self.n_trajectories_per_context,
                     sum(mode_encoding[c, successes[c, :] == 1] == 3) / self.n_trajectories_per_context])

        mode_probs /= (mode_probs.sum(1).reshape(-1, 1) + 1e-12)
        print(f'p(m|c) {mode_probs}')

        entropy = - (mode_probs * torch.log(mode_probs + 1e-12) / torch.log(
            torch.tensor(n_modes))).sum(1).mean()

        wandb.log({'score': 0.5 * (success_rate + entropy)})
        wandb.log({'Metrics/successes': success_rate})
        wandb.log({'Metrics/entropy': entropy})
        wandb.log({'Metrics/distance': mean_distance.mean().item()})

        print(f'Mean Distance {mean_distance.mean().item()}')
        print(f'Successrate {success_rate}')
        print(f'entropy {entropy}')

        return successes, mode_encoding, mean_distance
    
    def denoise_dataset_offline(self, denoiser, source_dir, output_dir, base_sigma=0.002):
        """
        Denoise actions in PKL files without running simulation.
        Only modifies actions, keeps all observations the same.
        
        Args:
            denoiser: The trained denoiser model
            source_dir: Directory containing original noisy PKL files
            output_dir: Directory to save denoised PKL files
            base_sigma: Noise level to denoise (default: 0.002)
        """
        log.info('Starting offline dataset denoising (no simulation)')
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all PKL files
        pkl_files = glob.glob(os.path.join(source_dir, "*.pkl"))
        
        # Sort files
        def parse_filename(filepath):
            try:
                basename = os.path.basename(filepath)
                parts = basename.split('_')
                if len(parts) >= 3 and parts[0] == 'env':
                    context_num = int(parts[1])
                    traj_num = int(parts[2].split('.')[0])
                    return (context_num, traj_num)
            except (ValueError, IndexError):
                return None
            return None
        
        valid_files = [(f, parse_filename(f)) for f in pkl_files]
        valid_files = [(f, parsed) for f, parsed in valid_files if parsed is not None]
        pkl_files = [f for f, parsed in sorted(valid_files, key=lambda x: x[1])]
        
        print(f"Found {len(pkl_files)} PKL files to denoise")
        
        # Progress bar
        try:
            from tqdm import tqdm
            pkl_files_iter = tqdm(pkl_files, desc="Denoising files")
        except ImportError:
            pkl_files_iter = pkl_files
            print("Install tqdm for progress bar: pip install tqdm")
        
        denoised_count = 0
        
        for pkl_file in pkl_files_iter:
            filename = os.path.basename(pkl_file)
            
            # Load original PKL data
            with open(pkl_file, 'rb') as f:
                env_data = pickle.load(f)
            
            # Extract actions (deltas between consecutive desired positions)
            robot_des_pos = env_data['robot']['des_c_pos']
            actions = robot_des_pos[1:] - robot_des_pos[:-1]  # Original noisy actions
            
            # Get number of timesteps
            n_timesteps = len(env_data['robot']['c_pos'])
            
            # Build observations for each timestep
            dataset_obs = np.array([
                np.concatenate((
                    env_data['robot']['des_c_pos'][t],
                    env_data['robot']['c_pos'][t],        # Robot position (3)
                    env_data['red-box']['pos'][t],       # Red box position (3)
                    env_data['red-box']['quat'][t],      # Red box orientation (4)
                    env_data['green-box']['pos'][t],     # Green box position (3)
                    env_data['green-box']['quat'][t],     # Green box orientation (4)
                    env_data['red-target']['pos'][t],  # Red target position (3)
                    env_data['green-target']['pos'][t],  # Green target position (3)
                ))
                for t in range(n_timesteps)
            ])
            
            # Initialize denoised actions array
            denoised_actions = []
            
            # Denoise each action
            prev_action = robot_des_pos[0]  # Initial position
            fixed_z = robot_des_pos[0, 2]
            for action_idx, noisy_action in enumerate(actions):
                # Get observation at this timestep
                obs = dataset_obs[action_idx]
                
                # Concatenate previous action position with observation
                # state = np.concatenate((prev_action, obs))
                state = obs
                # Prepare action for denoising
                action_tensor = torch.from_numpy(noisy_action).float().reshape(1, -1)
                
                # Save y and z components (keep them unchanged)
                y_components = action_tensor[0, 1:2].clone()
                
                # Denoise the action
                denoised_action = denoiser.sde_sampler_denoise(
                    noisy_actions=action_tensor,
                    state=state,
                    base_sigma=base_sigma
                )
                
                # Restore y and z components
                y_components_tensor = torch.tensor(y_components).to(denoised_action.device)
                denoised_action[0, 1:2] = y_components_tensor

                # Convert to numpy
                denoised_action = denoised_action.cpu().numpy()[0]
                
                # Add to previous position to get absolute position
                denoised_abs_pos = denoised_action + prev_action
                
                # Store denoised action
                denoised_actions.append(denoised_abs_pos)
                
                # Update previous action for next iteration
                prev_action = denoised_abs_pos
            
            # Convert to numpy array and add initial position
            denoised_actions = np.array(denoised_actions)
            denoised_des_c_pos = np.vstack([robot_des_pos[0:1], denoised_actions])
            
            # Create new env_data with denoised actions
            denoised_env_data = env_data.copy()
            denoised_env_data['robot'] = env_data['robot'].copy()
            denoised_env_data['robot']['des_c_pos'] = denoised_des_c_pos
            
            # Optional: Update des_j_pos, des_j_vel, des_j_acc if needed
            # For now, we keep them as is (they won't match exactly, but that's okay for offline denoising)
            
            # Save denoised data
            output_path = os.path.join(output_dir, filename)
            with open(output_path, 'wb') as f:
                pickle.dump(denoised_env_data, f)
            
            denoised_count += 1
            
            if denoised_count % 10 == 0:
                print(f"Denoised {denoised_count}/{len(pkl_files)} files")
        
        print(f"Denoising complete! Processed {denoised_count} files")
        print(f"Denoised dataset saved to: {output_dir}")
        
        return denoised_count

    def denoise_dataset_multiple(self, denoiser, source_dir, output_dir, sigma_x=0.002, sigma_y=0.002, sigma_z=0.002,
                                 sigma_scaling="legacy"):
        # sigma_scaling: "legacy" (original) or "std" (sigma / action std per axis), see DiffusionSDE.sde_sampler_denoise
        """
        Denoise actions in PKL files without running simulation.
        Only modifies actions, keeps all observations the same.
        
        Args:
            denoiser: The trained denoiser model
            source_dir: Directory containing original noisy PKL files
            output_dir: Directory to save denoised PKL files
            base_sigma: Noise level to denoise (default: 0.002)
        """
        log.info('Starting offline dataset denoising (no simulation)')
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all PKL files
        pkl_files = glob.glob(os.path.join(source_dir, "*.pkl"))
        
        # Sort files
        def parse_filename(filepath):
            try:
                basename = os.path.basename(filepath)
                parts = basename.split('_')
                if len(parts) >= 3 and parts[0] == 'env':
                    context_num = int(parts[1])
                    traj_num = int(parts[2].split('.')[0])
                    return (context_num, traj_num)
            except (ValueError, IndexError):
                return None
            return None
        
        valid_files = [(f, parse_filename(f)) for f in pkl_files]
        valid_files = [(f, parsed) for f, parsed in valid_files if parsed is not None]
        pkl_files = [f for f, parsed in sorted(valid_files, key=lambda x: x[1])]
        
        print(f"Found {len(pkl_files)} PKL files to denoise")
        
        # Progress bar
        try:
            from tqdm import tqdm
            pkl_files_iter = tqdm(pkl_files, desc="Denoising files")
        except ImportError:
            pkl_files_iter = pkl_files
            print("Install tqdm for progress bar: pip install tqdm")
        
        denoised_count = 0
        
        for pkl_file in pkl_files_iter:
            filename = os.path.basename(pkl_file)
            
            # Load original PKL data
            with open(pkl_file, 'rb') as f:
                env_data = pickle.load(f)
            
            # Extract actions (deltas between consecutive desired positions)
            robot_des_pos = env_data['robot']['des_c_pos'][:, :2]
            actions = robot_des_pos[1:] - robot_des_pos[:-1]  # Original noisy actions
            
            # Get number of timesteps
            n_timesteps = len(env_data['robot']['c_pos'])
            
            # Build observations for each timestep
            dataset_obs = []
            for t in range(n_timesteps):
                red_quat = np.tan(quat2euler(env_data['red-box']['quat'][t:t+1])[:, -1:]).flatten()
                green_quat = np.tan(quat2euler(env_data['green-box']['quat'][t:t+1])[:, -1:]).flatten()
                
                obs = np.concatenate([
                    env_data['robot']['des_c_pos'][t, :2],      # 2
                    env_data['robot']['c_pos'][t, :2],          # 2
                    env_data['red-box']['pos'][t, :2],          # 2
                    red_quat,                                    # 1
                    env_data['green-box']['pos'][t, :2],        # 2
                    green_quat                                   # 1
                ])
                dataset_obs.append(obs)
            dataset_obs = np.array(dataset_obs) 
            # Denoise all actions of the trajectory in one batch per axis. Each action's denoiser
            # input (noisy action + observation) comes from the file, so timesteps are independent;
            # with S_churn=0 the sampler is deterministic, so this matches the per-step loop.
            action_tensor = torch.from_numpy(actions).float()
            denoised_batch = np.zeros_like(actions)
            with torch.no_grad():
                for axis_idx, sigma in enumerate([sigma_x, sigma_y]):
                    # Denoise full action with this sigma, keep only this axis
                    temp_denoised = denoiser.sde_sampler_denoise(
                        noisy_actions=action_tensor,
                        state=dataset_obs[:len(actions)],
                        base_sigma=sigma,
                        sigma_scaling=sigma_scaling,
                        axis=axis_idx
                    ).cpu().numpy()
                    denoised_batch[:, axis_idx] = temp_denoised[:, axis_idx]

            denoised_actions = []

            prev_action = robot_des_pos[0]  # Initial position

            for denoised_action in denoised_batch:
                # Add to previous position
                denoised_abs_pos = denoised_action + prev_action

                denoised_actions.append(denoised_abs_pos)
                prev_action = denoised_abs_pos

            # Convert to numpy array and add initial position
            denoised_actions = np.array(denoised_actions)

            denoised_des_c_pos_2d = np.vstack([robot_des_pos[0:1], denoised_actions])  # Shape: (T, 2)
        
            original_z = env_data['robot']['des_c_pos'][:, 2:3]  # Shape: (T, 1)
            denoised_des_c_pos = np.hstack([denoised_des_c_pos_2d, original_z])  # Shape: (T, 3)
            
            # Create new env_data with denoised actions
            denoised_env_data = env_data.copy()
            denoised_env_data['robot'] = env_data['robot'].copy()
            denoised_env_data['robot']['des_c_pos'] = denoised_des_c_pos
            
            # Optional: Update des_j_pos, des_j_vel, des_j_acc if needed
            # For now, we keep them as is (they won't match exactly, but that's okay for offline denoising)
            
            # Save denoised data
            output_path = os.path.join(output_dir, filename)
            with open(output_path, 'wb') as f:
                pickle.dump(denoised_env_data, f)
            
            denoised_count += 1
            
            if denoised_count % 10 == 0:
                print(f"Denoised {denoised_count}/{len(pkl_files)} files")
        
        print(f"Denoising complete! Processed {denoised_count} files")
        print(f"Denoised dataset saved to: {output_dir}")
        
        return denoised_count

    def test_offline_denoising(self, denoiser , sigma=0.002, iteration=1, gmm_sigma=0.004):
        """
        Test method to run offline denoising without simulation.
        
        Args:
            denoiser: The denoiser model
            sigma: Base sigma for denoising
            iteration: Current iteration number
            gmm_sigma: GMM sigma value
        """
        log.info('Starting offline denoising test')
        # Source directory (always the noisy dataset)
        source_dir = f"{D3IL_ROOT}/rollout_data/noisy_rollouts/noisy_dataset_sigma{sigma}_t400/success"
        
        # Output directory (parameterized by iteration)
        output_dir = f"{D3IL_ROOT}/rollout_data/noisy_rollouts/GMM_test/dataset_iter_{iteration}_sigma{sigma}_GMM{gmm_sigma}"
        
        print(f"Source directory: {source_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Denoising with sigma: {gmm_sigma}")
        # Verify source exists
        if not os.path.exists(source_dir):
            raise FileNotFoundError(f"Source directory not found: {source_dir}")
        
        denoised_count = self.denoise_dataset_offline(
            denoiser=denoiser,
            source_dir=source_dir,
            output_dir=output_dir,
            base_sigma=gmm_sigma
        )
        
        print(f"Successfully denoised {denoised_count} trajectories")
        print(f"Output saved to: {output_dir}")
        return denoised_count

    def denoising_3D(self, denoiser , sigma_x=0, sigma_y=0, sigma_z=0, iteration=1):
        """
        Denoising 3D trajectories (x, y, z).
        """
        log.info('Starting offline denoising test for 3D human demonstration')
        source_dir = f"{D3IL_ROOT}/environments/dataset/data/pushing/all_data"
        output_dir = f"{D3IL_ROOT}/rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/original_dataset_iter_{iteration}"
    
        print(f"Source directory: {source_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Denoising with sigma_x={sigma_x}, sigma_y={sigma_y}, sigma_z={sigma_z}")
    
        if not os.path.exists(source_dir):
            raise FileNotFoundError(f"Source directory not found: {source_dir}")

        denoised_count = self.denoise_dataset_multiple(
            denoiser=denoiser,
            source_dir=source_dir,
            output_dir=output_dir,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            # sigma_z=sigma_z
        )
        
        print(f"Successfully denoised {denoised_count} trajectories")
        print(f"Output saved to: {output_dir}")

        return denoised_count