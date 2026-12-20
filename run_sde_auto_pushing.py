import os
import logging
import random
import shutil

import hydra
import numpy as np

import wandb
from omegaconf import DictConfig, OmegaConf
import torch


log = logging.getLogger(__name__)


OmegaConf.register_new_resolver(
     "add", lambda *numbers: sum(numbers)
)
torch.cuda.empty_cache()


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

# Add this function at the top of your file
def inspect_sde_model(agent, title="SDE Model Parameters"):
    """Print detailed information about SDE diffusion model parameters"""
    print(f"\n{'=' * 50}")
    print(f"  {title}")
    print(f"{'=' * 50}")
    
    # Basic agent parameters
    print(f"Agent type: {type(agent).__name__}")
    print(f"Device: {agent.device}")
    
    # SDE specific parameters
    sde_params = [
        'sigma_min', 'sigma_max', 'P_mean', 'P_std', 'rho', 
        'S_churn', 'S_min', 'S_max', 'S_noise', 'sigma_data'
    ]
    
    print("\nSDE Parameters:")
    for param in sde_params:
        if hasattr(agent, param):
            value = getattr(agent, param)
            print(f"  {param}: {value}")
        else:
            print(f"  {param}: Not found")
    
    # Model parameters
    print("\nModel Parameters:")
    if hasattr(agent, 'model'):
        model = agent.model
        print(f"  Model type: {type(model).__name__}")
        
        # Check if model has SDE parameters
        for param in ['sigma_min', 'sigma_max', 'sigma_data', 'predict_epsilon']:
            if hasattr(model, param):
                value = getattr(model, param)
                print(f"  model.{param}: {value}")
        
        # Check internal components
        if hasattr(model, 'map_noise'):
            print(f"  Noise embedding: {type(model.map_noise).__name__}")
        
        # Check network architecture parameters
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total trainable parameters: {num_params}")
    
    # EMA parameters
    if hasattr(agent, 'use_ema'):
        print(f"\nEMA enabled: {agent.use_ema}")
        if hasattr(agent, 'ema_helper') and agent.use_ema:
            print(f"  EMA decay: {agent.ema_helper.decay if hasattr(agent.ema_helper, 'decay') else 'unknown'}")
    
    print(f"{'=' * 50}\n")

def find_latest_model_dir(base_dir):
    """Find the most recent timestamped directory"""
    if not os.path.exists(base_dir):
        return None
    
    # Get all date folders (YYYY-MM-DD)
    date_dirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) 
                 if os.path.isdir(os.path.join(base_dir, d)) and len(d) == 10]
    
    if not date_dirs:
        return None
    
    # Find latest date folder
    latest_date = max(date_dirs, key=os.path.getmtime)
    
    # Get all time folders (HH-MM-SS)
    time_dirs = [os.path.join(latest_date, t) for t in os.listdir(latest_date)
                 if os.path.isdir(os.path.join(latest_date, t)) and len(t) == 8]
    
    if not time_dirs:
        return None
    
    return max(time_dirs, key=os.path.getmtime)

def copy_to_pretrained(source, target):
    """Copy trained model to pretrained directory"""
    print(f"\n{'='*60}")
    print(f"Copying model:")
    print(f"  From: {source}")
    print(f"  To:   {target}")
    print(f"{'='*60}")
    
    os.makedirs(target, exist_ok=True)
    
    # Clear target directory
    for item in os.listdir(target):
        path = os.path.join(target, item)
        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)
    
    # Copy all files
    for item in os.listdir(source):
        s = os.path.join(source, item)
        t = os.path.join(target, item)
        if os.path.isfile(s):
            shutil.copy2(s, t)
        elif os.path.isdir(s):
            shutil.copytree(s, t, dirs_exist_ok=True)
    
    print("Copy complete!\n")

# Continue to train from model path
current_path = os.path.dirname(os.path.abspath(__file__))
###########

@hydra.main(config_path="configs", config_name="pushing_config_SDE_train_auto.yaml")
def main(cfg: DictConfig) -> None:

    # if cfg.seed in [0, 1]:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    # elif cfg.seed in [2, 3]:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    # elif cfg.seed in [4, 5]:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = "2"

    set_seed_everywhere(cfg.seed)

    iteration = cfg.get('iteration', 1)
    sigma = cfg.get('sigma', 0.002)
    gmm_sigma = cfg.get('gmm_sigma', 0.004)

    if iteration == 1:
        num_epochs = 100
    elif iteration in [2, 3]:
        num_epochs = 50
    else:  # iteration >= 4
        num_epochs = 50
    
    cfg.agents.epoch = num_epochs
    
    print(f"\n{'='*60}")
    print(f"Running Training - Iteration {iteration}")
    print(f"Sigma: {sigma}, GMM Sigma: {gmm_sigma}")
    print(f"{'='*60}\n")

    current_path = os.path.dirname(os.path.abspath(__file__))
    prev_iteration = iteration - 1

    if iteration == 1:
        # First iteration loads from clean pretrained model
        pretrained_dir = os.path.join(
            current_path, 
            f"logs/pushing/runs/ddpm_SDE/pretrained/clean/pretrain_human_100_consistent"
        )
        dataset_name = f"original_dataset_iter_{iteration}"
        train_data_path = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}/train_files_sde.pkl"
        eval_data_path = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}/eval_files_sde.pkl"
        bp_data_dir = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}"
    else:
        # Subsequent iterations load from previous iteration
        pretrained_dir = os.path.join(
            current_path, 
            f"logs/pushing/runs/ddpm_SDE/pretrained/original_dataset/iter_{prev_iteration}"
        )
        dataset_name = f"original_dataset_iter_{iteration}"
        train_data_path = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}/train_files_sde.pkl"
        eval_data_path = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}/eval_files_sde.pkl"
        bp_data_dir = f"rollout_data/noisy_rollouts/GMM_test/pushing/original_dataset/{dataset_name}"
    
    cfg.train_data_path = train_data_path
    cfg.eval_data_path = eval_data_path
    cfg.bp_data_dir = bp_data_dir

    print(f"Loading pretrained model from: {pretrained_dir}")
    print(f"Training data path: {train_data_path}")
    print(f"Eval data path: {eval_data_path}\n")

    # Verify paths exist
    if not os.path.exists(pretrained_dir):
        raise FileNotFoundError(f"Model not found: {pretrained_dir}")
    if not os.path.exists(os.path.join(current_path, train_data_path)):
        raise FileNotFoundError(f"Train data not found: {train_data_path}")
    if not os.path.exists(os.path.join(current_path, eval_data_path)):
        raise FileNotFoundError(f"Eval data not found: {eval_data_path}")

    # init wandb logger and config from hydra path
    wandb.config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        group=cfg.group,
        mode="disabled",
        config=wandb.config
    )
    agent = hydra.utils.instantiate(cfg.agents)

    # Print parameter stats BEFORE loading pretrained model
    def print_param_stats(model, title="Model Parameters"):
        print(f"\n===== {title} =====")
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}")
        
        # Print statistics for a few sample layers
        for name, param in list(model.named_parameters())[:5]:  # First 5 parameters
            print(f"{name}: shape={param.shape}, mean={param.data.mean().item():.6f}, std={param.data.std().item():.6f}")
        print("=" * (len(title) + 14))
    
    # Print initial model parameters
    print_param_stats(agent.model, "INITIAL Model Parameters")

    agent.load_pretrained_model(pretrained_dir, sv_name=agent.eval_model_name)

    print_param_stats(agent.model, "LOADED Model Parameters")
    
    print(f"Loaded pretrained agent from {pretrained_dir}")
    print(f"Current working dir is: {agent.working_dir}")

    # train the agent
    print(f"\n{'='*60}")
    print(f"Starting training for iteration {iteration}")
    print(f"{'='*60}\n")
    agent.train_agent()
    print(f"Training complete\n")
    
    # Copy to pretrained directory
    base_dir = os.path.join(current_path, "logs/pushing/runs/ddpm_SDE")
    latest = find_latest_model_dir(base_dir)

    if latest:
        target = os.path.join(current_path,
            f"logs/pushing/runs/ddpm_SDE/pretrained/original_dataset/iter_{iteration}")
        copy_to_pretrained(latest, target)
    else:
        print("WARNING:  Could not find trained model to copy\n")

    # Evaluate
    agent.load_pretrained_model(agent.working_dir, sv_name=agent.eval_model_name)
    inspect_sde_model(agent, "SDE Model After Instantiation")
    print(f"Model architecture: {agent.model}")
    print(f"Loading from: {agent.working_dir}")
    print(f"Path exists: {os.path.exists(agent.working_dir)}")
    print(f"Path contents: {os.listdir(agent.working_dir) if os.path.exists(agent.working_dir) else 'N/A'}")
    
    # simulate the model
    # env_sim = hydra.utils.instantiate(cfg.simulation)
    # env_sim.test_agent(agent)

    log.info(f"Training for iteration {iteration} done!")

    wandb.finish()


if __name__ == "__main__":
    main()