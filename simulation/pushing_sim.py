import logging
import multiprocessing as mp
import os
import random
from datetime import datetime
import shutil
import pickle

import numpy as np
import torch
import wandb
from environments.d3il.envs.gym_pushing_env.gym_pushing.envs.pushing import Block_Push_Env
from environments.d3il.gamepad_control.logger.logger import Logger as data_logger
from environments.dataset.geo_transform import quat2euler 
from agents.utils.sim_path import sim_framework_path
from simulation.base_sim import BaseSim

log = logging.getLogger(__name__)


train_contexts = np.load(sim_framework_path("environments/dataset/data/pushing/train_contexts.pkl"),
                         allow_pickle=True)

test_contexts = np.load(sim_framework_path("environments/dataset/data/pushing/test_contexts.pkl"),
                        allow_pickle=True)


def calculate_mean_frames(directory):
    """Calculate average number of frames across all trajectories."""
    
    if not os.path.exists(directory):
        print(f"WARNING:  Directory not found: {directory}")
        return None
    
    pkl_files = [f for f in os.listdir(directory) if f.endswith('.pkl')]
    
    if len(pkl_files) == 0:
        print(f"WARNING:  No pickle files found in {directory}")
        return None
    
    frame_counts = []
    
    for file in pkl_files:
        file_path = os.path.join(directory, file)
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            # Count frames from any consistent data source
            # Try multiple keys in order of preference
            if 'robot' in data and 'c_pos' in data['robot']:
                num_frames = len(data['robot']['c_pos'])
            elif 'red-box' in data and 'pos' in data['red-box']:
                num_frames = len(data['red-box']['pos'])
            elif 'green-box' in data and 'pos' in data['green-box']:
                num_frames = len(data['green-box']['pos'])
            elif 'push-box' in data and 'pos' in data['push-box']:  # For aligning task
                num_frames = len(data['push-box']['pos'])
            else:
                print(f"WARNING:  Cannot find position data in {file}, keys: {list(data.keys())}")
                continue
            
            frame_counts.append(num_frames)
            print(f"   {file}: {num_frames} frames")
                
        except Exception as e:
            print(f"WARNING:  Error reading {file}: {e}")
            continue
    
    if len(frame_counts) == 0:
        print(f"WARNING:  No valid trajectories found")
        return None
    
    mean_frames = np.mean(frame_counts)
    print(f"\nFrame Count Statistics:")
    print(f"   Total trajectories: {len(frame_counts)}")
    print(f"   Mean frames: {mean_frames:.1f}")
    print(f"   Min frames: {np.min(frame_counts)}")
    print(f"   Max frames: {np.max(frame_counts)}")
    
    return mean_frames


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

    def eval_agent(self, agent, contexts, n_trajectories, mode_encoding, successes, 
                   mean_distance, pid, cpu_set, save_rollouts=False, rollout_dir=None):

        print(os.getpid(), cpu_set)
        assign_process_to_cpu(os.getpid(), cpu_set)

        env = Block_Push_Env(render=self.render)
        env.start()

        # Use sim seed (can be overridden per run) + pid for deterministic-but-different runs
        base_seed = int(getattr(self, "seed", 0))
        worker_seed = base_seed + int(pid)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        np.random.seed(worker_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(worker_seed)
            torch.cuda.manual_seed_all(worker_seed)

        # Setup rollout directories if saving
        success_counters = {context: 0 for context in contexts}
        if save_rollouts and rollout_dir:
            success_dir = os.path.join(rollout_dir, "success")
            failure_dir = os.path.join(rollout_dir, "failure")
            os.makedirs(success_dir, exist_ok=True)
            os.makedirs(failure_dir, exist_ok=True)
            print(f"Saving rollouts to: {rollout_dir}")

        for context in contexts:
            for i in range(n_trajectories):

                agent.reset()

                # Reset loggers if saving rollouts
                if save_rollouts:
                    # Reset object loggers
                    if hasattr(env, 'log_dict'):
                        for obj_logger in env.log_dict.values():
                            if hasattr(obj_logger, 'reset'):
                                obj_logger.reset()
                    
                    # Reset robot logger
                    if hasattr(env, 'robot') and hasattr(env.robot, 'robot_logger'):
                        if hasattr(env.robot.robot_logger, 'reset'):
                            env.robot.robot_logger.reset()
                    
                    # Reset camera loggers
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
                        **env.log_dict
                    )
                    logger.start()

                    # Initialize robot logger attributes
                    for attr in ["time_stamp", "sim_step", "wall_clock", "j_pos", "j_vel", 
                                "c_pos", "c_vel", "c_quat", "des_c_pos", "des_c_quat",
                                "des_j_pos", "des_j_vel", "des_j_acc", "gripper_width"]:
                        if hasattr(env.robot.robot_logger, attr):
                            setattr(env.robot.robot_logger, attr, [])

                print(f'Context {context} Rollout {i}')
                
                obs = env.reset(random=False, context=test_contexts[context])

                pred_action = env.robot_state()
                fixed_z = pred_action[2:]
                done = False

                while not done:

                    obs = np.concatenate((pred_action[:2], obs))

                    pred_action = agent.predict(obs)
                    pred_action = pred_action[0] + obs[:2]

                    pred_action = np.concatenate((pred_action, fixed_z, [0, 1, 0, 0]), axis=0)

                    obs, reward, done, info = env.step(pred_action)

                    # Log robot state if saving rollouts
                    if save_rollouts:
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

                        # Copy data from robot to robot_logger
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

                # Save PKL file if requested
                if save_rollouts:
                    # Store final mode
                    env.robot.robot_logger.final_mode = int(info['mode'])
                    
                    status = "success" if info['success'] else "failure"
                    save_dir = success_dir if status == "success" else failure_dir
                    
                    if status == "success":
                        success_counters[context] += 1
                        custom_filename = f"env_{context+1:03d}_{success_counters[context]-1:02d}.pkl"
                    else:
                        custom_filename = f"env_{context+1:03d}_fail_{i:02d}.pkl"
                    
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

                    for attr_name in final_name_mapping.keys():
                        if not hasattr(env.robot.robot_logger, attr_name):
                            setattr(env.robot.robot_logger, attr_name, [])
                    
                    logger.save(custom_filename)

                mode_encoding[context, i] = torch.tensor(info['mode'])
                successes[context, i] = torch.tensor(info['success'])
                mean_distance[context, i] = torch.tensor(info['mean_distance'])

    ################################
    # we use multi-process for the simulation
    # n_contexts: the number of different contexts of environment
    # n_trajectories_per_context: test each context for n times, this is mostly used for multi-modal data
    # n_cores: the number of cores used for simulation
    ###############################
    def test_agent(self, agent, save_rollouts=False, rollout_dir=None, batch_dir=None):

        log.info('Starting trained model evaluation')

        mode_encoding = torch.zeros([self.n_contexts, self.n_trajectories_per_context]).share_memory_()
        successes = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()
        mean_distance = torch.zeros((self.n_contexts, self.n_trajectories_per_context)).share_memory_()

        contexts = np.arange(self.n_contexts)

        workload = self.n_contexts // self.n_cores

        num_cpu = mp.cpu_count()
        cpu_set = list(range(num_cpu))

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
                        "save_rollouts": save_rollouts,
                        "rollout_dir": rollout_dir,
                    },
                )
                print("Start {}".format(i))
                p.start()
                p_list.append(p)
            [p.join() for p in p_list]

        else:
            self.eval_agent(agent, contexts, self.n_trajectories_per_context, 
                          mode_encoding, successes, mean_distance, 0, set([0]),
                          save_rollouts=save_rollouts, rollout_dir=rollout_dir)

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

        # Count modes
        total_mode_0 = (mode_encoding == 0).sum().item()
        total_mode_1 = (mode_encoding == 1).sum().item()
        total_mode_2 = (mode_encoding == 2).sum().item()
        total_mode_3 = (mode_encoding == 3).sum().item()

        successful_mode_0 = ((mode_encoding == 0) & (successes == 1)).sum().item()
        successful_mode_1 = ((mode_encoding == 1) & (successes == 1)).sum().item()
        successful_mode_2 = ((mode_encoding == 2) & (successes == 1)).sum().item()
        successful_mode_3 = ((mode_encoding == 3) & (successes == 1)).sum().item()

        wandb.log({'score': 0.5 * (success_rate + entropy)})
        wandb.log({'Metrics/successes': success_rate})
        wandb.log({'Metrics/entropy': entropy})
        wandb.log({'Metrics/distance': mean_distance.mean().item()})

        print(f'Mean Distance {mean_distance.mean().item()}')
        print(f'Successrate {success_rate}')
        print(f'entropy {entropy}')
        print(f'Mode 0 count {total_mode_0}, Successful: {successful_mode_0}')
        print(f'Mode 1 count {total_mode_1}, Successful: {successful_mode_1}')
        print(f'Mode 2 count {total_mode_2}, Successful: {successful_mode_2}')
        print(f'Mode 3 count {total_mode_3}, Successful: {successful_mode_3}')

        # Calculate mean completion time from rollout pkl files if batch_dir provided
        mean_completion_time = None
        if batch_dir and rollout_dir:
            success_rollout_dir = os.path.join(rollout_dir, "success")
            mean_completion_time = calculate_mean_frames(success_rollout_dir)
            if mean_completion_time is not None:
                wandb.log({'Metrics/mean_completion_time': mean_completion_time})
                print(f"Mean Completion Time (frames): {mean_completion_time:.2f}")

        # Save results to file if batch_dir provided
        if batch_dir:
            # Ensure batch directory exists
            os.makedirs(batch_dir, exist_ok=True)
            
            # Save results file in the batch directory
            batch_name = os.path.basename(batch_dir)
            result_file = os.path.join(batch_dir, f"{batch_name}_results.txt")
            
            with open(result_file, 'w') as f:
                f.write(f"Batch: {batch_name}\n")
                f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"\n")
                f.write(f"Mean Distance: {mean_distance.mean().item():.6f}\n")
                f.write(f"Success Rate: {success_rate:.6f}\n")
                f.write(f"Entropy: {entropy.item() if torch.is_tensor(entropy) else entropy:.6f}\n")
                if mean_completion_time is not None:
                    f.write(f"Mean Completion Time (frames): {mean_completion_time:.2f}\n")
                f.write(f"\n")
                f.write(f"Mode 0 count: {total_mode_0}, Successful: {successful_mode_0}\n")
                f.write(f"Mode 1 count: {total_mode_1}, Successful: {successful_mode_1}\n")
                f.write(f"Mode 2 count: {total_mode_2}, Successful: {successful_mode_2}\n")
                f.write(f"Mode 3 count: {total_mode_3}, Successful: {successful_mode_3}\n")
            
            print(f"\nResults saved to: {result_file}\n")

        return {
            'successes': successes,
            'mode_encoding': mode_encoding,
            'mean_distance': mean_distance.mean().item(),
            'success_rate': success_rate,
            'entropy': entropy.item() if torch.is_tensor(entropy) else entropy,
            'mode_0_count': total_mode_0,
            'mode_1_count': total_mode_1,
            'mode_2_count': total_mode_2,
            'mode_3_count': total_mode_3,
            'successful_mode_0_count': successful_mode_0,
            'successful_mode_1_count': successful_mode_1,
            'successful_mode_2_count': successful_mode_2,
            'successful_mode_3_count': successful_mode_3,
        }
