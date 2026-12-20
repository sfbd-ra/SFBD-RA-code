import os
import logging
import hydra
import numpy as np
import wandb
from omegaconf import DictConfig, OmegaConf
import torch
import copy
from agents.utils.sim_path import sim_framework_path
from auxiliary.data_split import split_dataset
# Import SFBD model and utilities
from agents.models.diffusion.sde_diffusion import SDEDiffusion
from agents.models.diffusion.diffusion_models_2 import DiffusionMLPNetwork
current_path = os.path.dirname(os.path.abspath(__file__))
FIXED_SIGMA = 0.002
SIGMA_X = 0.00022565
SIGMA_Y = 0.00018706
SIGMA_Z = 0.00001000
# SIGMA_X = 0.004
# SIGMA_Y = 0.004
# SIGMA_Z = 0.004

## Denoiser model pat
log = logging.getLogger(__name__)

OmegaConf.register_new_resolver(
     "add", lambda *numbers: sum(numbers)
)
torch.cuda.empty_cache()

@hydra.main(config_path="configs", config_name="aligning_sim_denoise_automated.yaml")
def main(cfg: DictConfig):
    # init wandb logger and config from hydra path
    wandb.config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    iteration = cfg.get('iteration', 1)
    sigma = cfg.get('sigma', 0.002)
    gmm_sigma = cfg.get('gmm_sigma', 0.004)
    print(f"\n{'='*60}")
    print(f"Running Denoising - Iteration {iteration}")
    print(f"Sigma: {sigma}, GMM Sigma: {gmm_sigma}")
    print(f"{'='*60}\n")
    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        mode="disabled",
        config=wandb.config
    )
    # Contamination rate of the pretraining subset; override from the command line with +contam=25
    contam = cfg.get('contam', 100)
    contam_dir = f"environments/dataset/data/aligning/all_data/contaminated_subsets/sigma_{sigma}/contam_{contam}"
    pretrain_path = f'logs/aligning/clean/runs/ddpm_SDE/pretrained/clean/pretrain_sigma{sigma}_{contam}'
    train_file_path = f'{contam_dir}/train_files_sde.pkl'
    eval_file_path = f'{contam_dir}/eval_files_sde.pkl'
    print(f"Contamination: {contam}%")
    if iteration == 1:
        # First iteration loads from clean pretrained model
        denoiser_dir = os.path.join(
            current_path,
            pretrain_path
        )
        dataset_name = contam_dir
        train_data_path = train_file_path
        eval_data_path = eval_file_path
        rp_data_dir = contam_dir
    else:
        denoiser_dir = os.path.join(
            current_path, 
            f"logs/aligning/clean/runs/ddpm_SDE/pretrained/sigma{sigma}/GMM_test/sigma{gmm_sigma}/iter_{iteration-1}"
        )
        dataset_name = f"dataset_iter_{iteration-1}_sigma{sigma}_GMM{gmm_sigma}"
        train_data_path = f"rollout_data/noisy_rollouts/GMM_test/{dataset_name}/train_files_sde.pkl"
        eval_data_path = f"rollout_data/noisy_rollouts/GMM_test/{dataset_name}/eval_files_sde.pkl"
        rp_data_dir = f"rollout_data/noisy_rollouts/GMM_test/{dataset_name}" 

    output_data_dir = os.path.join(
        current_path,
        f"rollout_data/noisy_rollouts/GMM_test/dataset_iter_{iteration}_sigma{sigma}_GMM{gmm_sigma}"
    )
    
    cfg.train_data_path = train_data_path
    cfg.eval_data_path = eval_data_path
    cfg.rp_data_dir = rp_data_dir

    print(f"Denoiser model path: {denoiser_dir}")
    print(f"Train data path: {train_data_path}")
    print(f"Eval data path: {eval_data_path}\n")
    print(f"Data directory: {rp_data_dir}\n")
    # Check if denoiser directory exists
    if not os.path.exists(denoiser_dir):
        raise FileNotFoundError(f"Denoiser directory not found: {denoiser_dir}")
    
    denoiser_cfg = copy.deepcopy(cfg)
    
    denoiser = hydra.utils.instantiate(denoiser_cfg.agents)
    denoiser.load_pretrained_model(denoiser_dir, sv_name=denoiser.eval_model_name)
    denoiser.model.eval()


    print(f"Denoiser model loaded successfully!")
    print(f"Denoiser architecture: {denoiser.model}\n")
    print(f"-----------------------------------------------------------------")
    print(f"Beginning denoising process for iteration {iteration}")
    print(f"-----------------------------------------------------------------\n")

    env_sim = hydra.utils.instantiate(cfg.simulation)
    env_sim.test_offline_denoising(
        denoiser, 
        sigma=sigma, 
        iteration=iteration, 
        gmm_sigma=gmm_sigma,
        # optional subset of the noisy dataset; override from the command line with +noisy_subset=outside722
        noisy_subset=cfg.get('noisy_subset')
    )
    # env_sim.denoising_3D(denoiser, sigma_x=SIGMA_X, sigma_y=SIGMA_Y, sigma_z=SIGMA_Z)
    print(f"\n Denoising complete for iteration {iteration}")

    # Step 2: Split the denoised dataset
    print(f"\n{'='*60}")
    print(f"Splitting dataset for iteration {iteration}")
    print(f"{'='*60}\n")
    
    split_dataset(
        data_dir=output_data_dir,
        train_ratio=0.9,
        max_files=1500
    )
    
    print(f"\nDataset split complete for iteration {iteration}")
    print(f"Files saved:")
    print(f"  - {os.path.join(output_data_dir, 'train_files_sde.pkl')}")
    print(f"  - {os.path.join(output_data_dir, 'eval_files_sde.pkl')}")
    
    log.info(f"Iteration {iteration} complete!")
    log.info("done")
if __name__ == "__main__":
    main()