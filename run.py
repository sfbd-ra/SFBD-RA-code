import os
import logging
import random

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

@hydra.main(config_path="configs", config_name="aligning_config_SDE_train.yaml")
# @hydra.main(config_path="configs", config_name="avoiding_config.yaml")
def main(cfg: DictConfig) -> None:

    # if cfg.seed in [0, 1]:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    # elif cfg.seed in [2, 3]:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    # elif cfg.seed in [4, 5]:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = "2"

    set_seed_everywhere(cfg.seed)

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
    
    # train the agent
    agent.train_agent()
    
    print(f"working dir is : {agent.working_dir}")
    # load the model performs best on the evaluation set
    agent.load_pretrained_model(agent.working_dir, sv_name=agent.eval_model_name)
    inspect_sde_model(agent, "SDE Model After Instantiation")
    print(f"Model architecture: {agent.model}")
    print(f"Loading from: {agent.working_dir}")
    print(f"Path exists: {os.path.exists(agent.working_dir)}")
    print(f"Path contents: {os.listdir(agent.working_dir) if os.path.exists(agent.working_dir) else 'N/A'}")
    # simulate the model
    # env_sim = hydra.utils.instantiate(cfg.simulation)
    # env_sim.test_agent(agent)

    log.info("done")

    wandb.finish()


if __name__ == "__main__":
    main()