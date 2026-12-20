import logging
import multiprocessing as mp
import os
import random
import glob
import pickle
from environments.d3il.envs.gym_avoiding_env.gym_avoiding.envs.avoiding import ObstacleAvoidanceEnv
import time
import numpy as np
import torch
import wandb
from numpy.random import Generator, PCG64
from simulation.base_sim import BaseSim
from environments.d3il.gamepad_control.logger.logger import Logger as data_logger
D3IL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root

log = logging.getLogger(__name__)


def assign_process_to_cpu(pid, cpus):
    os.sched_setaffinity(pid, cpus)


class Avoiding_Sim(BaseSim):
    def __init__(
            self,
            seed: int,
            device: str,
            render: bool,
            n_cores: int = 1,
            n_trajectories: int = 30
    ):
        super().__init__(seed, device, render, n_cores)
        self.n_trajectories = n_trajectories

    def eval_agent(self, agent, n_trajectories, mode_encoding, successes, robot_c_pos, pid, cpu_set, 
                   iteration=2, sigma=0.002, human_demo=True):

        print(os.getpid(), cpu_set)
        assign_process_to_cpu(os.getpid(), cpu_set)

        env = ObstacleAvoidanceEnv(render=self.render)
        env.start()

        # Using random seed for each rollout
        seed = int(time.time()) % 100000
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # rng variable for generating gaussian noise
        rng = Generator(PCG64(seed))
        noise_percentage = 2
        print(f"Using seed: {seed}")

        # Setup save directories
        if human_demo:
            rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/avoiding/original_denoise_rollout_iter_{iteration}"
        else:
            rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/avoiding/denoise_rollout_iter_{iteration}_sigma{sigma}"
        
        success_dir = os.path.join(rollout_dir, "success")
        failure_dir = os.path.join(rollout_dir, "failure")
        os.makedirs(success_dir, exist_ok=True)
        os.makedirs(failure_dir, exist_ok=True)

        success_counter = 0

        for i in range(n_trajectories):

            agent.reset()

            # Reset loggers
            if hasattr(env, 'log_dict'):
                for obj_logger in env.log_dict.values():
                    if hasattr(obj_logger, 'reset'):
                        obj_logger.reset()
            
            if hasattr(env, 'robot') and hasattr(env.robot, 'robot_logger'):
                if hasattr(env.robot.robot_logger, 'reset'):
                    env.robot.robot_logger.reset()
                    
            if hasattr(env, 'cam_dict'):
                for cam in env.cam_dict.values():
                    if hasattr(cam, 'reset'):
                        cam.reset()

            # Initialize data logger
            logger = data_logger(
                env.scene,
                env.manager,
                env.robot,
                cam_loggers=env.cam_dict if hasattr(env, 'cam_dict') else {},
                **env.log_dict if hasattr(env, 'log_dict') else {}
            )
            logger.start()

            # Clear robot logger attributes
            for attr in ["time_stamp", "sim_step", "wall_clock", "j_pos", "j_vel", 
                        "c_pos", "c_vel", "c_quat", "des_c_pos", "des_c_quat",
                        "des_j_pos", "des_j_vel", "des_j_acc", "gripper_width"]:
                if hasattr(env.robot.robot_logger, attr):
                    setattr(env.robot.robot_logger, attr, [])

            print(f'core {pid}, Rollout {i}')

            obs = env.reset()
            print(f"Starting position: {env.robot.current_c_pos}")

            pred_action = env.robot_state()
            fixed_z = pred_action[2:]
            done = False

            c_pos = [env.robot.current_c_pos]

            while not done:

                obs = np.concatenate((pred_action[:2], obs))
                pred_action = agent.predict(obs)
                pred_action = pred_action[0] + obs[:2]
        
                # Add noise to the action predicted by the agent
                scale = np.abs(pred_action) * (noise_percentage / 100)
                noise = rng.normal(0, 1, size=pred_action.shape) * scale
                pred_action += noise

                pred_action = np.concatenate((pred_action, fixed_z, [0, 1, 0, 0]), axis=0)

                obs, reward, done, info = env.step(pred_action)

                c_pos.append(env.robot.current_c_pos)

                # Log robot data
                attr_mapping = {
                    "current_j_pos": "joint_pos",
                    "current_j_vel": "joint_vel",
                    "current_c_pos": "cart_pos",
                    "current_c_vel": "cart_vel",
                    "current_c_quat": "cart_quat",
                    "des_c_pos": "des_c_pos",
                    "des_quat": "des_quat",
                    "des_joint_pos": "des_joint_pos",
                    "des_joint_vel": "des_joint_vel",
                    "des_joint_acc": "des_joint_acc",
                    "time_stamp": "time_stamp",
                    "step_count": "step",
                    "gripper_width": "gripper_width"
                }

                for robot_attr, logger_attr in attr_mapping.items():
                    if hasattr(env.robot, robot_attr):
                        if not hasattr(env.robot.robot_logger, logger_attr):
                            setattr(env.robot.robot_logger, logger_attr, [])
                        current_value = getattr(env.robot, robot_attr)
                        getattr(env.robot.robot_logger, logger_attr).append(current_value)

                # Handle wall_clock specially
                if hasattr(env.robot, "time_keeper") and hasattr(env.robot.time_keeper, "wall_clock"):
                    if not hasattr(env.robot.robot_logger, "wall_clock"):
                        setattr(env.robot.robot_logger, "wall_clock", [])
                    getattr(env.robot.robot_logger, "wall_clock").append(env.robot.time_keeper.wall_clock)
                
                target_pos = pred_action[:3]
                logger.log(env.robot.time_stamp, target_pos.copy())

            if done:
                print(f"Ending position: {env.robot.current_c_pos}")

            # Store final mode
            env.robot.robot_logger.final_mode = np.array(info[0]).tolist() if isinstance(info[0], np.ndarray) else info[0]
            
            # Save PKL file
            status = "success" if info[1] else "failure"
            save_dir = success_dir if status == "success" else failure_dir
            
            if status == "success":
                custom_filename = f"env_{pid:03d}_{success_counter:02d}.pkl"
                success_counter += 1
            else:
                custom_filename = f"env_{pid:03d}_fail_{i:02d}.pkl"
            
            logger.root_dir = save_dir
            print(f"State: {status}, saving to {save_dir}/{custom_filename}")

            # Ensure all expected attributes exist
            final_name_mapping = {
                "joint_pos": "joint_pos",
                "joint_vel": "joint_vel",
                "cart_pos": "cart_pos",
                "cart_vel": "cart_vel",
                "cart_quat": "cart_quat",
                "des_c_pos": "des_c_pos",
                "des_quat": "des_quat",
                "des_joint_pos": "des_joint_pos",
                "des_joint_vel": "des_joint_vel",
                "des_joint_acc": "des_joint_acc",
                "time_stamp": "time_stamp",
                "step": "step",
                "wall_clock": "wall_clock",
                "gripper_width": "gripper_width",
                "final_mode": "final_mode",
            }

            for attr_name, logger_name in final_name_mapping.items():
                if not hasattr(env.robot.robot_logger, attr_name):
                    setattr(env.robot.robot_logger, attr_name, [])
            
            logger.save(custom_filename)

            # Store results
            c_pos = torch.tensor(np.array(c_pos))[:, :2]
            max_steps = robot_c_pos.shape[1]
            steps = min(c_pos.shape[0], max_steps)
            robot_c_pos[pid * n_trajectories + i, :steps, :] = c_pos[:steps]

            info_array = np.array(info[0]).flatten()
            expected_size = mode_encoding.shape[1]
            if len(info_array) <= expected_size:
                mode_encoding[pid * n_trajectories + i, :len(info_array)] = torch.tensor(info_array)
            else:
                mode_encoding[pid * n_trajectories + i, :] = torch.tensor(info_array[:expected_size])
            successes[pid * n_trajectories + i] = torch.tensor(info[1])

    def test_agent(self, agent, iteration=1, sigma=0.002, human_demo=True):

        log.info('Starting trained model evaluation')

        robot_c_pos = torch.zeros([self.n_trajectories, 150, 2]).share_memory_()
        mode_encoding = torch.zeros([self.n_trajectories, 9]).share_memory_()
        successes = torch.zeros(self.n_trajectories).share_memory_()

        num_cpu = mp.cpu_count()
        cpu_set = list(range(num_cpu))

        print(f"n_cores: {self.n_cores}, there are cpus: {num_cpu}")
        ctx = mp.get_context('spawn')

        p_list = []
        if self.n_cores > 1:
            for i in range(self.n_cores):
                p = ctx.Process(
                    target=self.eval_agent,
                    kwargs={
                        "agent": agent,
                        "n_trajectories": self.n_trajectories // self.n_cores,
                        "mode_encoding": mode_encoding,
                        "successes": successes,
                        "robot_c_pos": robot_c_pos,
                        "pid": i,
                        "cpu_set": set(cpu_set[i:i + 1]),
                        "iteration": iteration,
                        "sigma": sigma,
                        "human_demo": human_demo,
                    },
                )
                print("Start {}".format(i))
                p.start()
                p_list.append(p)
            [p.join() for p in p_list]

        else:
            self.eval_agent(agent, self.n_trajectories, mode_encoding, successes, robot_c_pos, 
                          0, set([0]), iteration=iteration, sigma=sigma, human_demo=human_demo)

        success_rate = torch.mean(successes).item()

        # calculate entropy
        data = mode_encoding[successes == 1].numpy()
        data_decimal = data.dot(1 << np.arange(data.shape[-1]))
        _, counts = np.unique(data_decimal, return_counts=True)
        mode_dist = counts / np.sum(counts)
        entropy = - np.sum(mode_dist * (np.log(mode_dist) / np.log(24)))

        wandb.log({'score': (success_rate * 0.8 + entropy * 0.2)})
        wandb.log({'Metrics/successes': success_rate})
        wandb.log({'Metrics/entropy': entropy})

        print(f'Successrate {success_rate}')
        print(f'entropy {entropy}')

        return successes, entropy

    def denoise_dataset_multiple(self, denoiser, source_dir, output_dir, sigma_x=0.002, sigma_y=0.002):
        """
        Denoise actions in PKL files with different sigma values per axis.
        For avoiding task: only denoise x and y, keep z unchanged.

        Args:
        denoiser: The trained denoiser model
        source_dir: Directory containing original noisy PKL files
        output_dir: Directory to save denoised PKL files
        sigma_x: Noise level for x-axis (default: 0.002)
        sigma_y: Noise level for y-axis (default: 0.002)
    """
        log.info('Starting offline dataset denoising with multiple sigmas (no simulation)')
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all PKL files
        pkl_files = glob.glob(os.path.join(source_dir, "*.pkl"))
        
        # Sort files by name
        pkl_files = sorted(pkl_files)
        
        print(f"Found {len(pkl_files)} PKL files to denoise")
        print(f"Using sigma_x={sigma_x}, sigma_y={sigma_y}")
        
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
            
            # Extract robot desired positions (2D: x, y)
            robot_des_pos = env_data['robot']['des_c_pos'][:, :2]
            actions = robot_des_pos[1:] - robot_des_pos[:-1]  # Original noisy actions
            
            # Get number of timesteps
            n_timesteps = len(env_data['robot']['c_pos'])
            
            # Build observations for each timestep
            dataset_obs = np.array([
                np.concatenate((
                    env_data['robot']['des_c_pos'][t, :2],  # Desired position (2)
                    env_data['robot']['c_pos'][t, :2],       # Current position (2)
                ))
                for t in range(n_timesteps)
            ])
            
            # Initialize denoised actions array
            denoised_actions = []
            
            # Denoise each action
            prev_action = robot_des_pos[0]  # Initial position (2D)
            
            # Denoise all axes with different sigmas
            for action_idx, noisy_action in enumerate(actions):
                obs = dataset_obs[action_idx]
                state = obs
                
                action_tensor = torch.from_numpy(noisy_action).float().reshape(1, -1)
                
                # Denoise each axis with its specific sigma
                denoised_action = torch.zeros_like(action_tensor)
                
                for axis_idx, sigma in enumerate([sigma_x, sigma_y]):
                    # Denoise full action with this sigma
                    temp_denoised = denoiser.sde_sampler_denoise(
                        noisy_actions=action_tensor,
                        state=state,
                        base_sigma=sigma
                    )
                    # Keep only this axis's denoised value
                    denoised_action[0, axis_idx] = temp_denoised[0, axis_idx]
                
                # Convert to numpy
                denoised_action = denoised_action.cpu().numpy()[0]
                
                # Add to previous position
                denoised_abs_pos = denoised_action + prev_action
                
                denoised_actions.append(denoised_abs_pos)
                prev_action = denoised_abs_pos
            
            # Convert to numpy array and add initial position
            denoised_actions = np.array(denoised_actions)
            denoised_des_c_pos_2d = np.vstack([robot_des_pos[0:1], denoised_actions])  # Shape: (T, 2)
            
            # Add back the z-coordinate (unchanged)
            original_z = env_data['robot']['des_c_pos'][:, 2:3]  # Shape: (T, 1)
            denoised_des_c_pos = np.hstack([denoised_des_c_pos_2d, original_z])  # Shape: (T, 3)
            
            # Create new env_data with denoised actions
            denoised_env_data = env_data.copy()
            denoised_env_data['robot'] = env_data['robot'].copy()
            denoised_env_data['robot']['des_c_pos'] = denoised_des_c_pos
            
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
        
        # Sort files by name
        pkl_files = sorted(pkl_files)
        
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
            
            # Extract robot desired positions (2D: x, y)
            robot_des_pos = env_data['robot']['des_c_pos'][:, :2]
            actions = robot_des_pos[1:] - robot_des_pos[:-1]  # Original noisy actions
            
            # Get number of timesteps
            n_timesteps = len(env_data['robot']['c_pos'])
            
            # Build observations for each timestep (avoid obstacles environment)
            dataset_obs = np.array([
                np.concatenate((
                    env_data['robot']['des_c_pos'][t, :2],  # Desired position (2)
                    env_data['robot']['c_pos'][t, :2],       # Current position (2)
                    # Add obstacle positions if they exist in your env_data
                ))
                for t in range(n_timesteps)
            ])
            
            # Initialize denoised actions array
            denoised_actions = []
            
            # Denoise each action
            prev_action = robot_des_pos[0]  # Initial position (2D)
            
            for action_idx, noisy_action in enumerate(actions):
                # Get observation at this timestep
                obs = dataset_obs[action_idx]
                state = obs
                
                # Prepare action for denoising
                action_tensor = torch.from_numpy(noisy_action).float().reshape(1, -1)
                
                # Denoise the action
                denoised_action = denoiser.sde_sampler_denoise(
                    noisy_actions=action_tensor,
                    state=state,
                    base_sigma=base_sigma
                )
                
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
            denoised_des_c_pos_2d = np.vstack([robot_des_pos[0:1], denoised_actions])  # Shape: (T, 2)
            
            # Add back the z-coordinate (unchanged)
            original_z = env_data['robot']['des_c_pos'][:, 2:3]  # Shape: (T, 1)
            denoised_des_c_pos = np.hstack([denoised_des_c_pos_2d, original_z])  # Shape: (T, 3)
            
            # Create new env_data with denoised actions
            denoised_env_data = env_data.copy()
            denoised_env_data['robot'] = env_data['robot'].copy()
            denoised_env_data['robot']['des_c_pos'] = denoised_des_c_pos
            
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

    def test_offline_denoising(self, denoiser, sigma=0.002, iteration=1, gmm_sigma=0.004):
        """
        Test method to run offline denoising without simulation.
        
        Args:
            denoiser: The denoiser model
            sigma: Base sigma for denoising
            iteration: Current iteration number
            gmm_sigma: GMM sigma value
        """
        log.info('Starting offline denoising test for avoiding task')
        
        # Source directory (always the noisy dataset or human demo)
        source_dir = f"{D3IL_ROOT}/environments/dataset/data/avoiding/data"
        
        # Output directory (parameterized by iteration)
        output_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/avoiding/denoised_dataset_iter_{iteration}_GMM{gmm_sigma}"
        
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
        source_dir = f"{D3IL_ROOT}/environments/dataset/data/avoiding/data"
        output_dir = f"{D3IL_ROOT}/rollout_data/noisy_rollouts/GMM_test/avoiding/original_dataset/original_dataset_iter_{iteration}"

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