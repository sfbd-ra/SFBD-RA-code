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

log = logging.getLogger(__name__)

OmegaConf.register_new_resolver(
     "add", lambda *numbers: sum(numbers)
)
torch.cuda.empty_cache()

def calculate_mean_frames(directory):
    """Calculate average number of frames across all trajectories."""
    pkl_files = [f for f in os.listdir(directory) if f.endswith('.pkl')]
    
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
            # Adjust this based on your avoiding environment structure
            if 'robot' in data and 'c_pos' in data['robot']:
                num_frames = len(data['robot']['c_pos'])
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

@hydra.main(config_path="configs", config_name="avoiding_config_SDE_auto.yaml")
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
        f"logs/avoiding/runs/ddpm_SDE/pretrained/original_dataset/iter_{iteration}"
    )

    dataset_name = f"original_dataset_iter_{iteration}"
    data_directory = f"rollout_data/noisy_rollouts/GMM_test/avoiding/original_dataset/{dataset_name}"

    cfg.data_directory = data_directory

    print(f"Loading model from: {dir}")
    print(f"Data directory: {data_directory}\n")

    # Verify path exists
    if not os.path.exists(dir):
        raise FileNotFoundError(f"Model directory not found: {dir}")
    
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # init wandb logger and config from hydra path
    wandb.config = OmegaConf.to_container(cfg, resolve=True)

    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        mode="disabled",
        config=wandb.config
    )

    agent = hydra.utils.instantiate(cfg.agents)
    agent.model.eval()

    print(f"Loading pretrained model...")
    agent.load_pretrained_model(dir, sv_name=agent.eval_model_name)
    print(f"Model loaded successfully!")

    env_sim = hydra.utils.instantiate(cfg.simulation)
    
    # Run simulation
    successes, entropy = env_sim.test_agent(agent, iteration=iteration, human_demo=True)

    # Calculate success rate
    success_rate = torch.mean(successes).item()

    # Calculate mean distance (if applicable for avoiding task)
    # You may need to adjust this based on your environment's return values
    rollout_dir = os.path.join(
        current_path,
        f"rollout_data/denoise_testing/avoiding/original_denoise_rollout_iter_{iteration}/success"
    )

    print(f"\n{'='*60}")
    print(f"Calculating completion time from: {rollout_dir}")
    print(f"{'='*60}")
    
    mean_completion_time = calculate_mean_frames(rollout_dir)

    # Calculate mean distance (placeholder - adjust based on your avoiding environment)
    mean_distance = 0.0  # You may need to calculate this from the saved trajectories

    # Save results
    results_dir = os.path.join(
        current_path, 
        f"Analysis/SDE/results/avoiding/GMM"
    )
    os.makedirs(results_dir, exist_ok=True)
    
    # Original result file name
    result_file = f"iter_{iteration}_results.txt"
    result_path = os.path.join(results_dir, result_file)

    with open(result_path, 'w') as f:
        f.write(f"Iteration: {iteration}\n")
        f.write(f"Sigma: {sigma}\n")
        f.write(f"GMM Sigma: {gmm_sigma}\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"\n")
        f.write(f"Mean Distance: {mean_distance:.6f}\n")
        f.write(f"Success Rate: {success_rate:.6f}\n")
        f.write(f"Entropy: {entropy:.6f}\n")
        f.write(f"Mean Completion Time: {mean_completion_time:.2f}\n")

    # Print results
    print(f"\n{'='*60}")
    print(f"RESULTS - Iteration {iteration}")
    print(f"{'='*60}")
    print(f"Mean Distance:       {mean_distance:.6f}")
    print(f"Success Rate:        {success_rate:.6f}")
    print(f"Entropy:             {entropy:.6f}")
    print(f"Mean Completion Time: {mean_completion_time:.2f}")
    print(f"{'='*60}\n")
    
    print(f"Results saved to: {result_path}\n")
    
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