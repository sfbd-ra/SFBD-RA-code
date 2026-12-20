import os
import logging
import json
import shutil
from datetime import datetime
import hydra
import numpy as np
import wandb
import pickle

from omegaconf import DictConfig, OmegaConf
import torch
from agents.utils.sim_path import sim_framework_path
current_path = os.path.dirname(os.path.abspath(__file__))
# dir = os.path.join(current_path, "logs/aligning/clean/runs/ddpm_SDE/pretrained/sigma0.004/original(max400)")

# dir = os.path.join(current_path, "logs/aligning/clean/runs/ddpm_SDE/pretrained/sigma0.002/GMM_test/sigma0.004/3rd_iter")

# dir = os.path.join(current_path, "logs/aligning/clean/runs/ddpm_SDE/pretrained/noisy/09-41-31") # SDE
# dir = os.path.join(current_path, "logs/aligning/clean/runs/ddpm_SDE/pretrained/clean/09-52-58") # SDE
log = logging.getLogger(__name__)


OmegaConf.register_new_resolver(
     "add", lambda *numbers: sum(numbers)
)
torch.cuda.empty_cache()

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

@hydra.main(config_path="configs", config_name="pushing_config_SDE_auto.yaml")
# @hydra.main(config_path="configs", config_name="aligning_config.yaml")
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
        f"logs/pushing/runs/ddpm_SDE/pretrained/original_dataset/iter_{iteration}"
    )

    dataset_name = f"original_dataset_iter_{iteration}"
    train_data_path = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}/train_files_sde.pkl"
    eval_data_path = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}/eval_files_sde.pkl"
    bp_data_dir = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}"

    cfg.train_data_path = train_data_path
    cfg.eval_data_path = eval_data_path
    cfg.bp_data_dir = bp_data_dir

    print(f"Loading model from: {dir}")
    print(f"Train data: {train_data_path}")
    print(f"Eval data: {eval_data_path}")
    print(f"Data directory: {bp_data_dir}\n")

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
    results = env_sim.test_agent(agent, iteration=iteration, human_demo=True)

    rollout_dir = os.path.join(
        current_path,
        f"rollout_data/denoise_testing/pushing/original_denoise_rollout_iter_{iteration}/success"
    )

    print(f"\n{'='*60}")
    print(f"Calculating completion time from: {rollout_dir}")
    print(f"{'='*60}")
    
    mean_completion_time = calculate_mean_frames(rollout_dir)

    # Handle None case
    if mean_completion_time is None:
        print("WARNING:  Warning: No successful rollouts found, using 0 for completion time")
        mean_completion_time = 0.0

    results_dir = os.path.join(
        current_path, 
        f"Analysis/SDE/results/pushing/GMM"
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