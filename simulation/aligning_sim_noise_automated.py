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
D3IL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root

log = logging.getLogger(__name__)


train_contexts = np.load(sim_framework_path("environments/dataset/data/aligning/train_contexts.pkl"),
                         allow_pickle=True)

test_contexts = np.load(sim_framework_path("environments/dataset/data/aligning/test_contexts_new.pkl"),
                        allow_pickle=True)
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

    def eval_agent(self, 
                   agent, 
                   contexts, 
                   n_trajectories, 
                   mode_encoding, 
                   successes, 
                   mean_distance, 
                   pid, 
                   cpu_set, 
                   iteration=2, 
                   sigma=0.002, 
                   gmm_sigma=0.004,
                   human_demo=False):

        print(os.getpid(), cpu_set)
        assign_process_to_cpu(os.getpid(), cpu_set)

        env = Robot_Push_Env(render=self.render, if_vision=self.if_vision)
        # env.reset()
        env.start()

        # random.seed(pid)
        # torch.manual_seed(pid)
        # np.random.seed(pid)
        # print("Using seed:", self.seed)
        # print("Using pid:", pid)
        # my_seed = int(time.time()) % 100000
        # my_seed = 45
        my_seed = 45 + (iteration if iteration is not None else 0)
        print(f"Using my_seed: {my_seed}")
        random.seed(my_seed)
        torch.manual_seed(my_seed)
        np.random.seed(my_seed)
        # random.seed(seed)
        # torch.manual_seed(seed)
        # np.random.seed(seed)
        # rng variable for generating gaussian noise
        rng = Generator(PCG64(my_seed))
        noise_percentage = 40
        noise_probability = 0.0
        fixed_sigma = 0.000 # Standard deviation of noise 
        print(f"Generating noise with fixed sigma: {fixed_sigma} ")
        success_counters = {context: 0 for context in contexts}
        # Create directories for successful and failed rollouts
        print("Current working directory:", os.getcwd())

        if human_demo:
            rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/original_denoise_rollout_iter_{iteration}"
        else:
            rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/denoise_rollout_iter_{iteration}_sigma{sigma}_GMM{gmm_sigma}"
        success_dir = os.path.join(rollout_dir, "success")
        failure_dir = os.path.join(rollout_dir, "failure")
        os.makedirs(success_dir, exist_ok=True)
        os.makedirs(failure_dir, exist_ok=True)
        print(f"Number of test contexts: {len(test_contexts)}")
        for context in contexts:
            for i in range(n_trajectories):

                agent.reset()
                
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
                    save_images=False,  # evaluation rollouts: .pkl only, no per-step camera .jpg files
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
                        
                        pred_action = agent.predict((bp_image, inhand_image, des_robot_pos), if_vision=self.if_vision)
                        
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
                    raw_pred_actions = []
                    while not done:
                        
                        obs = np.concatenate((pred_action[:3], obs))
                        pred_action = agent.predict(obs)
                        pred_action = pred_action[0] + obs[:3]
                        pred_action = np.concatenate((pred_action, [0, 1, 0, 0]), axis=0)
                        obs, reward, done, info = env.step(pred_action)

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

                    # env.robot.robot_logger.raw_pred_actions = raw_pred_actions
                    env.robot.robot_logger.final_mode = int(info['mode'])  # Store as scalar

                    status = "success" if info['success'] else "failure"
                    save_dir = success_dir if status=="success" else failure_dir
                    if status == "success":
                        mode = int(info['mode'])
                        custom_filename = f"env_{context+1:03d}_{mode:02d}_{i:02d}.pkl"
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
                        "gripper_width": "gripper_width",
                        "final_mode": "final_mode",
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
                mean_distance[context, i] = torch.tensor(info['mean_distance'])


    def add_noise_to_action(self, pred_action, noise_percentage, noise_probability, rng):
        # Randomly decide whether to add noise (with probability = noise_probability)
        if rng.random() < noise_probability:
            # Add noise to the action predicted by the agent
            scale = np.abs(pred_action[:1]) * (noise_percentage / 100)
            noise = rng.normal(0, 1, size=1) * scale
            pred_action[:1] += noise
        return pred_action
    
    def add_noise_to_action_SDE_v2(self, pred_action, fixed_sigma, rng):
        # Make a copy to avoid modifying the original
        action_copy = pred_action.copy()
        
        # Extract the action array
        action = action_copy[0]
        
        # Create noise vector (same shape as action)
        noise = np.zeros_like(action)
        
        # Add noise ONLY to x-axis (first dimension)
        noise[0] = rng.normal(0, fixed_sigma)
        # print(f"Generated noise: {noise[0]}")
        # Add noise directly to the original action
        noisy_action = action + noise
        
        # Return with the original shape
        return noisy_action.reshape(1, 3)
    
    ################################
    # we use multi-process for the simulation
    # n_contexts: the number of different contexts of environment
    # n_trajectories_per_context: test each context for n times, this is mostly used for multi-modal data
    # n_cores: the number of cores used for simulation
    ###############################
    def test_agent(self, agent, iteration=1, sigma=0.002, gmm_sigma=0.004, human_demo=False):

        log.info('Starting trained model evaluation')

        mode_encoding = torch.zeros([self.n_contexts, self.n_trajectories_per_context]).share_memory_()
        successes = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()
        mean_distance = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()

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
                        "agent": agent,
                        "contexts": contexts[i * workload:(i + 1) * workload],
                        "n_trajectories": self.n_trajectories_per_context,
                        "mode_encoding": mode_encoding,
                        "successes": successes,
                        "mean_distance": mean_distance,
                        "pid": i,
                        "cpu_set": set(cpu_set[i:i + 1]),
                        "iteration": iteration,     
                        "sigma": sigma,              
                        "gmm_sigma": gmm_sigma,
                        "human_demo": human_demo,     
                    },
                )
                print("Start {}".format(i))
                p.start()
                p_list.append(p)
            [p.join() for p in p_list]

        else:
            self.eval_agent(agent, contexts, self.n_trajectories_per_context, 
                            mode_encoding, successes, mean_distance, 0, 
                            cpu_set=set([0]), 
                            iteration=iteration, 
                            sigma=sigma, 
                            gmm_sigma=gmm_sigma,
                            human_demo=human_demo
                        )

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

        total_mode_0 = (mode_encoding == 0).sum().item()
        total_mode_1 = (mode_encoding == 1).sum().item()

        successful_mode_0 = ((mode_encoding == 0) & (successes == 1)).sum().item()
        successful_mode_1 = ((mode_encoding == 1) & (successes == 1)).sum().item()

        wandb.log({'score': 0.5 * (success_rate + entropy)})
        wandb.log({'Metrics/successes': success_rate})
        wandb.log({'Metrics/entropy': entropy})
        wandb.log({'Metrics/distance': mean_distance.mean().item()})

        print(f'Mean Distance {mean_distance.mean().item()}')
        print(f'Successrate {success_rate}')
        print(f'entropy {entropy}')
        print(f'Mode 0 count {total_mode_0}')  
        print(f'Mode 1 count {total_mode_1}')  
        print(f'Successful Mode 0 count {successful_mode_0}')  
        print(f'Successful Mode 1 count {successful_mode_1}')  

        return {
            'mean_distance': mean_distance.mean().item(),
            'success_rate': success_rate,
            'entropy': entropy.item() if torch.is_tensor(entropy) else entropy,
            'mode_0_count': total_mode_0,
            'mode_1_count': total_mode_1,
            'successful_mode_0_count': successful_mode_0,
            'successful_mode_1_count': successful_mode_1   
        }
    