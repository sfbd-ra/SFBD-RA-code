# This file is for generating noisy rollouts for the Aligning simulation.

import logging
import os
import time
import cv2
import multiprocessing as mp
import random
from environments.d3il.envs.gym_aligning_env.gym_aligning.envs.aligning import Robot_Push_Env
from environments.d3il.gamepad_control.logger.logger import Logger as data_logger
import numpy as np
import torch
import wandb
from numpy.random import Generator, PCG64
from simulation.base_sim import BaseSim
from agents.utils.sim_path import sim_framework_path
from environments.d3il.d3il_sim.utils.geometric_transformation import euler2quat
import pickle
import glob
D3IL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
log = logging.getLogger(__name__)


train_contexts = np.load(sim_framework_path("environments/dataset/data/aligning/train_contexts.pkl"),
                         allow_pickle=True)

# Change to test_contexts_new for getting rollout for comparison
test_contexts = np.load(sim_framework_path("environments/dataset/data/aligning/test_contexts_new.pkl"),
                        allow_pickle=True)
# Change to test_contexts_new_2000 for denoising step
# test_contexts = np.load(sim_framework_path("environments/dataset/data/aligning/test_contexts_new_2000.pkl"),
#                         allow_pickle=True)

def assign_process_to_cpu(pid, cpus):
    os.sched_setaffinity(pid, cpus)


class Aligning_Sim(BaseSim):
    def __init__(
            self,
            seed: int,
            device: str,
            render: bool,
            n_cores: int = 1,
            n_contexts: int = 30,
            n_trajectories_per_context: int = 1,
            if_vision: bool = False
    ):
        super().__init__(seed, device, render, n_cores, if_vision)

        self.n_contexts = n_contexts
        self.n_trajectories_per_context = n_trajectories_per_context

    def eval_agent(self, denoiser, generator, contexts, n_trajectories, mode_encoding, successes, mean_distance, avg_mean_distance, pid, cpu_set):

        print(os.getpid(), cpu_set)
        assign_process_to_cpu(os.getpid(), cpu_set)

        env = Robot_Push_Env(render=self.render, if_vision=self.if_vision)
        # env.reset()
        env.start()

        random.seed(pid)
        torch.manual_seed(pid)
        np.random.seed(pid)
        print("Using seed:", self.seed)
        print("Using pid:", pid)
        # my_seed = int(time.time()) % 100000
        my_seed = 45
        # random.seed(seed)
        # torch.manual_seed(seed)
        # np.random.seed(seed)
        # rng variable for generating gaussian noise
        rng = Generator(PCG64(my_seed))

        success_counters = {context: 0 for context in contexts}
        # Create directories for successful and failed rollouts
        print(" RUNNING SCRIPTS FOR DENOISING STEP AND GENERATING ROLLOUTS ")
        print("Current working directory:", os.getcwd())
        rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/original_noisy_sde_sigma0.002_v2"
        print(f"Number of test contexts: {len(test_contexts)}")
        print(f"Number of test contexts being used in this run: {len(contexts)}")
        success_dir = os.path.join(rollout_dir, "success")
        failure_dir = os.path.join(rollout_dir, "failure")
        os.makedirs(success_dir, exist_ok=True)
        os.makedirs(failure_dir, exist_ok=True)


        for context in contexts:
            for i in range(n_trajectories):
                generator.reset()
                denoiser.reset()
                
                # Reset any other object loggers
                if hasattr(env, 'log_dict'):
                    for obj_logger in env.log_dict.values():
                        if hasattr(obj_logger, 'reset'):
                            obj_logger.reset()
                # Reset the robot's internal state and logger
                if hasattr(env, 'robot') and hasattr(env.robot, 'robot_logger'):
                    if hasattr(env.robot.robot_logger, 'reset'):
                        env.robot.robot_logger.reset()
                # Reset camera loggers to clear their internal buffers
                if hasattr(env, 'cam_dict'):
                    for cam in env.cam_dict.values():
                        if hasattr(cam, 'reset'):
                            cam.reset()

                logger = data_logger(
                    env.scene,
                    env.manager,
                    env.robot,
                    cam_loggers=env.cam_dict,
                    **env.log_dict
                )

                
                logger.start()

                print(f'Context {context} Rollout {i}')

                # Initialize all logger attributes as empty lists
                for attr in ["time_stamp", "sim_step", "wall_clock", "j_pos", "j_vel", 
                                    "c_pos", "c_vel", "c_quat", "des_c_pos", "des_c_quat",
                                    "des_j_pos", "des_j_vel", "des_j_acc", "gripper_width"]:
                    if hasattr(env.robot.robot_logger, attr):
                        # Clear any existing data
                        if isinstance(getattr(env.robot.robot_logger, attr), list):
                            setattr(env.robot.robot_logger, attr, [])
                        else:
                            setattr(env.robot.robot_logger, attr, [])

                obs = env.reset(random=False, context=test_contexts[context])
                # obs = env.reset(random=False, context=test_context_1)

                if self.if_vision:
                    env_state, bp_image, inhand_image = obs
                    bp_image = bp_image.transpose((2, 0, 1)) / 255.
                    inhand_image = inhand_image.transpose((2, 0, 1)) / 255.

                    des_robot_pos = env_state[:3]
                    done = False

                    while not done:
                        pred_action = generator.predict((bp_image, inhand_image, des_robot_pos), if_vision=self.if_vision)
                        pred_action = generator.predict((bp_image, inhand_image, des_robot_pos), if_vision=self.if_vision)
                        
                        pred_action = pred_action[0] + des_robot_pos

                        pred_action = np.concatenate((pred_action, [0, 1, 0, 0]), axis=0)
                        obs, reward, done, info = env.step(pred_action)

                        des_robot_pos = pred_action[:3]

                        robot_pos, bp_image, inhand_image = obs

                        # cv2.imshow('0', bp_image)
                        # cv2.waitKey(1)
                        #
                        # cv2.imshow('1', inhand_image)
                        # cv2.waitKey(1)

                        bp_image = bp_image.transpose((2, 0, 1)) / 255.
                        inhand_image = inhand_image.transpose((2, 0, 1)) / 255.

                else:
                    pred_action = env.robot_state()
                    done = False
                    _run_mean_distances = []
                    while not done:
                        # Saving obs before concatenating
                        obs = np.concatenate((pred_action[:3], obs))
                        # Generating action using the noisy generator - Equivalent to noisy images dataset
                        pred_action = generator.predict(obs)
                        yz_components = pred_action[0, 1:3].copy()  # Properly extract both y AND z
                        # print(f"action before denoising: {pred_action}")
                        # Denoising previous action using the denoiser model
                        pred_action = denoiser.sde_sampler_denoise(noisy_actions=pred_action, state=obs).cpu() 
                        yz_components_tensor = torch.tensor(yz_components).to(pred_action.device)
                        pred_action[0, 1:3] = yz_components_tensor
                        # print(f"action after denoising (x only, y/z preserved): {pred_action}")
                        pred_action = pred_action[0] + obs[:3]


                        pred_action = np.concatenate((pred_action, [0, 1, 0, 0]), axis=0)
                        # print(f'Location of the robot: {obs[:3]}')
                        obs, reward, done, info = env.step(pred_action)
                        _run_mean_distances.append(info['mean_distance'])
                        # Debug what's available directly
                        # print("Robot dir:", [method for method in dir(env.robot) if not method.startswith('_') and not callable(getattr(env.robot, method))])
                        
                        # Store robot state data in the robot_logger with correct attribute names
                        attr_mapping = {
                            "current_j_pos": "joint_pos",  # j_pos in save
                            "current_j_vel": "joint_vel",  # j_vel in save
                            "current_c_pos": "cart_pos",   # c_pos in save
                            "current_c_vel": "cart_vel",   # c_vel in save
                            "current_c_quat": "cart_quat", # c_quat in save
                            "des_c_pos": "des_c_pos",
                            "des_quat": "des_quat",        # des_c_quat in save
                            "des_joint_pos": "des_joint_pos", # des_j_pos in save
                            "des_joint_vel": "des_joint_vel", # des_j_vel in save
                            "des_joint_acc": "des_joint_acc", # des_j_acqc in save
                            "time_stamp": "time_stamp",
                            "step_count": "step",
                            # "wall_clock": "wall_clock",
                            "gripper_width": "gripper_width"
                        }
                        
                        # Copy data from robot to robot_logger with correct naming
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

                    status = "success" if env.success else "failure"
                    save_dir = success_dir if status=="success" else failure_dir
                    if status == "success":
                        mode = int(info['mode'])
                        custom_filename = f"env_{context+1:03d}_{mode:02d}.pkl"
                    else:
                        custom_filename = f"env_{context+1:03d}_fail_{i:02d}.pkl"
                    logger.root_dir = save_dir 

                    # Before saving, make sure the attributes exist with correct names
                    print(f"State:{status}, saving to {save_dir}/{custom_filename}")

                    # Before saving, ensure the expected names exist on robot_logger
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
                        "gripper_width": "gripper_width"
                    }
                    
                    # Ensure all attributes exist
                    for attr_name, logger_name in final_name_mapping.items():
                        if not hasattr(env.robot.robot_logger, attr_name):
                            setattr(env.robot.robot_logger, attr_name, [])

                    # if hasattr(env, 'cam_dict'):
                    #     for cam_name, cam in env.cam_dict.items():
                    #         if hasattr(cam, 'color_image') and len(cam.color_image) > 0:
                    #             # Print a hash of the first image to check if it's changing between runs
                    #             image_hash = hash(cam.color_image[0].tobytes())
                    #             print(f"Context {context}, Traj {i}: {cam_name} image hash: {image_hash}")
                                
                    #             # Save a debug image with context/trajectory in filename to compare visually
                    #             os.makedirs(debug_dir, exist_ok=True)
                    #             debug_img = os.path.join(debug_dir, f"debug_ctx{context}_traj{i}_{cam_name}.jpg")
                    #             cv2.imwrite(debug_img, cv2.cvtColor(cam.color_image[0], cv2.COLOR_RGB2BGR))
                    logger.save(custom_filename)
                    
                mode_encoding[context, i] = torch.tensor(info['mode'])
                successes[context, i] = torch.tensor(info['success'])
                avg_mean_distance[context, i] = torch.tensor(np.mean(_run_mean_distances))
                mean_distance[context, i] = torch.tensor(info['mean_distance'])

    ################################
    # we use multi-process for the simulation
    # n_contexts: the number of different contexts of environment
    # n_trajectories_per_context: test each context for n times, this is mostly used for multi-modal data
    # n_cores: the number of cores used for simulation
    ###############################
    def test_agent(self, denoiser, generator):

        log.info('Starting trained model evaluation')

        mode_encoding = torch.zeros([self.n_contexts, self.n_trajectories_per_context]).share_memory_()
        successes = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()
        mean_distance = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()
        avg_mean_distance = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()
        contexts = np.arange(self.n_contexts)
        # contexts = np.arange(1001, self.n_contexts)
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
                        "denoise": denoiser,
                        "generator": generator,
                        "contexts": contexts[i * workload:(i + 1) * workload],
                        "n_trajectories": self.n_trajectories_per_context,
                        "mode_encoding": mode_encoding,
                        "successes": successes,
                        "mean_distance": mean_distance,
                        "pid": i,
                        "cpu_set": set(cpu_set[i:i + 1]),
                    },
                )
                print("Start {}".format(i))
                p.start()
                p_list.append(p)
            [p.join() for p in p_list]

        else:
            self.eval_agent(denoiser, generator, contexts, self.n_trajectories_per_context, mode_encoding, successes, mean_distance, avg_mean_distance, 0, cpu_set=set([0]))

        n_modes = 2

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

        mode_probs /= (mode_probs.sum(1).reshape(-1, 1) + 1e-12)
        print(f'p(m|c) {mode_probs}')

        entropy = - (mode_probs * torch.log(mode_probs + 1e-12) / torch.log(
            torch.tensor(n_modes))).sum(1).mean()

        wandb.log({'score': 0.5 * (success_rate + entropy)})
        wandb.log({'Metrics/successes': success_rate})
        wandb.log({'Metrics/entropy': entropy})
        wandb.log({'Metrics/distance': mean_distance.mean().item()})

        print(f'Mean Distance over all episodes {mean_distance.mean().item()}')
        print(f'Avg Mean Distance over all episodes {avg_mean_distance.mean().item()}')
        print(f'Successrate {success_rate}')
        print(f'entropy {entropy}')

        return success_rate, mode_encoding#, mean_distance
    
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
                    env_data['push-box']['pos'][t],       # Box position (3)
                    env_data['push-box']['quat'][t],      # Box orientation (4)
                    env_data['target-box']['pos'][t],     # Target position (3)
                    env_data['target-box']['quat'][t]     # Target orientation (4)
                ))
                for t in range(n_timesteps)
            ])
            
            # Denoise all actions of the trajectory in one batched call. Each action is denoised from its own
            # recorded observation and noisy action (the steps do not depend on each other), so this gives the
            # same result as denoising them one by one (checked: max difference ~1e-7 m), ~150x faster.
            action_tensor = torch.from_numpy(actions).float()
            states = dataset_obs[:len(actions)]
            denoised = denoiser.sde_sampler_denoise(
                noisy_actions=action_tensor,
                state=states,
                base_sigma=base_sigma
            ).cpu().numpy()

            # Restore y and z components (only x is denoised)
            denoised[:, 1:3] = action_tensor[:, 1:3].numpy()

            # Add the denoised actions up from the initial position to get absolute positions
            denoised_actions = robot_des_pos[0] + np.cumsum(denoised, axis=0)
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

    def denoise_dataset_multiple(self, denoiser, source_dir, output_dir, sigma_x=0.002, sigma_y=0.002, sigma_z=0.002):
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
                    env_data['push-box']['pos'][t],       # Box position (3)
                    env_data['push-box']['quat'][t],      # Box orientation (4)
                    env_data['target-box']['pos'][t],     # Target position (3)
                    env_data['target-box']['quat'][t]     # Target orientation (4)
                ))
                for t in range(n_timesteps)
            ])
            
            # Initialize denoised actions array
            denoised_actions = []
            
            # Denoise each action
            prev_action = robot_des_pos[0]  # Initial position
            
            # Denoising all axes
            for action_idx, noisy_action in enumerate(actions):
                obs = dataset_obs[action_idx]
                state = obs
                
                action_tensor = torch.from_numpy(noisy_action).float().reshape(1, -1)
                
                # Denoise each axis with its specific sigma
                denoised_action = torch.zeros_like(action_tensor)
                
                for axis_idx, sigma in enumerate([sigma_x, sigma_y, sigma_z]):
                    # Denoise full action with this sigma
                    temp_denoised = denoiser.sde_sampler_denoise(
                        noisy_actions=action_tensor,
                        state=state,
                        base_sigma=sigma
                    )
                    # Keep only this axis's denoised value
                    denoised_action[0, axis_idx] = temp_denoised[0, axis_idx]
                
                # Print every 50 actions to track denoising progress
                # if action_idx % 50 == 0:
                #     print(f"\nFile: {filename}, Action {action_idx}")
                #     print(f"  Noisy:    [{action_tensor[0,0].item():+.10f}, {action_tensor[0,1].item():+.10f}, {action_tensor[0,2].item():+.10f}]")
                #     print(f"  Denoised: [{denoised_action[0,0].item():+.10f}, {denoised_action[0,1].item():+.10f}, {denoised_action[0,2].item():+.10f}]")
                #     print(f"  Change:   [{denoised_action[0,0].item()-action_tensor[0,0].item():+.10f}, "
                #         f"{denoised_action[0,1].item()-action_tensor[0,1].item():+.10f}, "
                #         f"{denoised_action[0,2].item()-action_tensor[0,2].item():+.10f}]")

                # Convert to numpy
                denoised_action = denoised_action.cpu().numpy()[0]
                
                # Add to previous position
                denoised_abs_pos = denoised_action + prev_action
                
                denoised_actions.append(denoised_abs_pos)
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

    def test_offline_denoising(self, denoiser , sigma=0.002, iteration=1, gmm_sigma=0.004, noisy_subset=None):
        """
        Test method to run offline denoising without simulation.
        
        Args:
            denoiser: The denoiser model
            sigma: Base sigma for denoising
            iteration: Current iteration number
            gmm_sigma: GMM sigma value
            noisy_subset: optional subset of the noisy dataset, folder noisy_dataset_sigma<s>_t400_<subset>
        """
        log.info('Starting offline denoising test')
        # Source directory (always the noisy dataset)
        subset = f"_{noisy_subset}" if noisy_subset else ""
        source_dir = f"{D3IL_ROOT}/rollout_data/noisy_rollouts/noisy_dataset_sigma{sigma}_t400{subset}/success"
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
        source_dir = f"{D3IL_ROOT}/rollout_data/training/aligning/inconsistent_data"
        output_dir = f"{D3IL_ROOT}/rollout_data/noisy_rollouts/GMM_test/original_dataset/original_dataset_iter_{iteration}"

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
            sigma_z=sigma_z
        )
        
        print(f"Successfully denoised {denoised_count} trajectories")
        print(f"Output saved to: {output_dir}")

        return denoised_count