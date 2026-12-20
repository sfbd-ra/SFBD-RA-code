import os
import logging
import json
import shutil
import time
from datetime import datetime
import hydra
import numpy as np
import wandb
import pickle

from omegaconf import DictConfig, OmegaConf
import torch
from agents.utils.sim_path import sim_framework_path
current_path = os.path.dirname(os.path.abspath(__file__))

log = logging.getLogger(__name__)

OmegaConf.register_new_resolver(
     "add", lambda *numbers: sum(numbers)
)
torch.cuda.empty_cache()

def calculate_mean_frames(directory, written_after=None):
    """
    Calculate average number of frames across all trajectories.

    The rollout folder is reused and not emptied between evaluations, so it can still hold files from
    earlier runs. If written_after (a time.time() timestamp) is given, only files written at or after it,
    i.e. by the current evaluation, are counted.
    """
    pkl_files = [f for f in os.listdir(directory) if f.endswith('.pkl')]
    if written_after is not None:
        n_all = len(pkl_files)
        pkl_files = [f for f in pkl_files if os.path.getmtime(os.path.join(directory, f)) >= written_after]
        print(f"   Using {len(pkl_files)} of {n_all} files (written by this evaluation)")
    
    if len(pkl_files) == 0:
        print(f" No pickle files found in {directory}")
        return None
    
    frame_counts = []
    
    for file in pkl_files:
        file_path = os.path.join(directory, file)
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            # Count frames (length of position array)
            push_positions = data['push-box']['pos']
            num_frames = len(push_positions)
            frame_counts.append(num_frames)
                
        except Exception as e:
            continue
    
    if len(frame_counts) == 0:
        return None
    
    mean_frames = np.mean(frame_counts)
    print(f"\n Frame Count Statistics:")
    print(f"   Total trajectories: {len(frame_counts)}")
    print(f"   Mean frames: {mean_frames:.1f}")
    
    return mean_frames

@hydra.main(config_path="configs", config_name="aligning_config_SDE_automated.yaml")
def main(cfg: DictConfig) -> None:

    # Get iteration parameters from config
    iteration = cfg.get('iteration', 1)
    sigma = cfg.get('sigma', 0.002)
    gmm_sigma = cfg.get('gmm_sigma', 0.004)
    batch_num = cfg.get('batch', None)  # Optional batch number

    print(f"\n{'='*60}")
    print(f"Running Simulation - Iteration {iteration}")
    print(f"Sigma: {sigma}, GMM Sigma: {gmm_sigma}")
    if batch_num:
        print(f"Batch: {batch_num}")
    print(f"{'='*60}\n")
    
    # Construct model directory path
    current_path = os.path.dirname(os.path.abspath(__file__))
    dir = os.path.join(
        current_path, 
        f"logs/aligning/clean/runs/ddpm_SDE/pretrained/sigma{sigma}/GMM_test/sigma{gmm_sigma}/iter_{iteration}"
    )

    dataset_name = f"dataset_iter_{iteration}_sigma{sigma}_GMM{gmm_sigma}"
    train_data_path = f"rollout_data/noisy_rollouts/GMM_test/{dataset_name}/train_files_sde.pkl"
    eval_data_path = f"rollout_data/noisy_rollouts/GMM_test/{dataset_name}/eval_files_sde.pkl"
    rp_data_dir = f"rollout_data/noisy_rollouts/GMM_test/{dataset_name}"

    cfg.train_data_path = train_data_path
    cfg.eval_data_path = eval_data_path
    cfg.rp_data_dir = rp_data_dir

    print(f"Loading model from: {dir}")
    print(f"Train data: {train_data_path}")
    print(f"Eval data: {eval_data_path}")
    print(f"Data directory: {rp_data_dir}\n")

    # Verify path exists
    if not os.path.exists(dir):
        raise FileNotFoundError(f"Model directory not found: {dir}")
    
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # init wandb logger and config from hydra path
    wandb.config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        mode="disabled",
        config=wandb.config
    )

    agent = hydra.utils.instantiate(cfg.agents)
    agent.model.eval()

    print(f"Model architecture: {agent.model}")
    print(f"Path exists: {os.path.exists(dir)}")
    print(f"Path contents: {os.listdir(dir)}")

    agent.load_pretrained_model(dir, sv_name=agent.eval_model_name)

    print(f"Model loaded successfully!")

    env_sim = hydra.utils.instantiate(cfg.simulation)
    eval_start = time.time()   # rollouts written from here on belong to this evaluation
    results = env_sim.test_agent(agent, iteration=iteration, sigma=sigma, gmm_sigma=gmm_sigma)

    rollout_dir = os.path.join(
        current_path,
        f"rollout_data/denoise_testing/denoise_rollout_iter_{iteration}_sigma{sigma}_GMM{gmm_sigma}/success"
    )

    print(f"\n{'='*60}")
    print(f"Calculating completion time from: {rollout_dir}")
    print(f"{'='*60}")
    
    mean_completion_time = calculate_mean_frames(rollout_dir, written_after=eval_start)

    results_dir = os.path.join(
        current_path, 
        f"Analysis/SDE/results/GMM/sigma{sigma}/GMM{gmm_sigma}"
    )
    os.makedirs(results_dir, exist_ok=True)
    
    # Original result file name (without batch prefix)
    result_file = f"iter_{iteration}_results.txt"
    result_path = os.path.join(results_dir, result_file)

    with open(result_path, 'w') as f:
        f.write(f"Iteration: {iteration}\n")
        f.write(f"Sigma: {sigma}\n")
        f.write(f"GMM Sigma: {gmm_sigma}\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"\n")
        f.write(f"Mean Distance: {results['mean_distance']:.6f}\n")
        f.write(f"Success Rate: {results['success_rate']:.6f}\n")
        f.write(f"Entropy: {results['entropy']:.6f}\n")
        f.write(f"Mean Completion Time: {mean_completion_time:.2f}\n") 

    print(f"\nResults saved to: {result_path}\n")
    print(f"   - Mean Distance: {results['mean_distance']:.6f}")
    print(f"   - Success Rate: {results['success_rate']:.6f}")
    print(f"   - Entropy: {results['entropy']:.6f}")
    print(f"   - Completion Time: {mean_completion_time:.2f}\n")
    
    # Save to batch folder if batch number provided
    if batch_num:
        batch_folder = os.path.join(
            results_dir,
            f"batch_{batch_num}"
        )
        os.makedirs(batch_folder, exist_ok=True)
        
        batch_result_file = f"iter_{iteration}_results.txt"
        batch_result_path = os.path.join(batch_folder, batch_result_file)
        shutil.copy2(result_path, batch_result_path)
        print(f"Copied to batch folder: {batch_result_path}\n")

    log.info(f"Simulation complete for iteration {iteration}")

    wandb.finish()


if __name__ == "__main__":
    main()