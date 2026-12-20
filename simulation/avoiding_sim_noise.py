import logging
import multiprocessing as mp
import os
import random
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
            rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/avoiding/avoiding_denoise_rollout_baseline"
        else:
            rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/avoiding/avoiding_denoise_rollout_baseline"
        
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
                mode = int(info[0])
                custom_filename = f"env_{pid:03d}_{mode:02d}.pkl"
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

        # Calculate entropy
        data = mode_encoding[successes == 1].numpy()
        data_decimal = data.dot(1 << np.arange(data.shape[-1]))
        _, counts = np.unique(data_decimal, return_counts=True)
        mode_dist = counts / np.sum(counts)
        entropy = - np.sum(mode_dist * (np.log(mode_dist) / np.log(24)))

        if human_demo:
            rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/avoiding/avoiding_denoise_rollout_baseline/success"
        else:
            rollout_dir = f"{D3IL_ROOT}/rollout_data/denoise_testing/avoiding/avoiding_denoise_rollout_baseline/success"
        
        mean_completion_time = self.calculate_mean_frames(rollout_dir)

        # Log to wandb
        wandb.log({'score': (success_rate * 0.8 + entropy * 0.2)})
        wandb.log({'Metrics/successes': success_rate})
        wandb.log({'Metrics/entropy': entropy})

        # Print metrics
        print(f'Successrate {success_rate}')
        print(f'entropy {entropy}')

        return successes, entropy
    
    def calculate_mean_frames(self, directory):
        """Calculate average number of frames across all trajectories."""
        import pickle
        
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
                
                # Count frames (length of position array)
                if 'robot' in data and 'c_pos' in data['robot']:
                    num_frames = len(data['robot']['c_pos'])
                    frame_counts.append(num_frames)
                    
            except Exception as e:
                print(f"WARNING:  Error loading {file}: {e}")
                continue
        
        if len(frame_counts) == 0:
            return None
        
        mean_frames = np.mean(frame_counts)
        print(f"\nFrame Count Statistics:")
        print(f"   Total trajectories: {len(frame_counts)}")
        print(f"   Mean frames: {mean_frames:.1f}")
        
        return mean_frames