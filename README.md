# SFBD-RA on D3IL

Code for the simulation experiments on the D3IL benchmark (Aligning, Avoiding and Pushing tasks).
Each iteration of the pipeline denoises the demonstrations with the current diffusion model, trains the
policy on the denoised data, and evaluates it in simulation.

The simulation environments, robot models and base agents are from
[D3IL](https://github.com/ALRhub/d3il) (MIT License, Autonomous Learning Robots Lab, KIT).

## Installation

```bash
bash install.sh                      # creates the conda environment and installs the simulator package
```

or create the environment from `conda_environment.yml` and run `cd environments/d3il && pip install -e .`.

MuJoCo 2.1.0 (`mujoco_py`) is also required:

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia
```

## Data

The demonstration datasets are not included. Download the D3IL datasets and place them under
`environments/dataset/data/` (`aligning/all_data`, `avoiding/data`, `pushing/all_data`).
The train/test contexts used for evaluation are included.

Expected locations (relative to the repository root):

| What | Path |
|---|---|
| Noisy demonstrations | `rollout_data/noisy_rollouts/noisy_dataset_sigma<sigma>_t400/success` |
| Clean pretraining subset (Aligning) | `environments/dataset/data/aligning/all_data/contaminated_subsets/sigma_<sigma>/contam_<rate>` |
| Pretrained model for iteration 1 (Aligning) | `logs/aligning/clean/runs/ddpm_SDE/pretrained/clean/pretrain_sigma<sigma>_<rate>` |

`auxiliary/clustering_data.py` computes jerk, path length and curvature for each demonstration and clusters
them with K-means to select the clean subset. `auxiliary/data_split.py` writes the train/eval file lists.

## Usage

Pretrain a policy:

```bash
python run.py
```

Run the iterative pipeline (denoise -> train -> simulate):

```bash
python master_script.py          --iterations 6 --batches 1 --sigma 0.004 --gmm_sigma 0.004   # Aligning
python master_script_avoiding.py --iterations 4 --batches 1 --sigma 0.002 --gmm_sigma 0.004   # Avoiding
python master_script_pushing.py  --iterations 4 --batches 1 --sigma 0.002 --gmm_sigma 0.004   # Pushing
```

Each step can also be run on its own, e.g. for Aligning:

```bash
python denoise_automated.py  iteration=1 sigma=0.004 gmm_sigma=0.004
python run_sde_automated.py  iteration=1 sigma=0.004 gmm_sigma=0.004
python run_sim_automated.py  iteration=1 sigma=0.004 gmm_sigma=0.004 batch=1
```

Models are written to `logs/`, rollouts to `rollout_data/` and results to `Analysis/SDE/results/`.
Configurations are in `configs/` (Hydra).

## Structure

```
agents/                 diffusion policy agents and models
configs/                Hydra configurations
environments/d3il/      simulator, task environments and robot/object models
environments/dataset/   dataset loaders, evaluation contexts
simulation/             evaluation and denoising rollouts per task
auxiliary/              clean-subset selection and data splits
master_script*.py       iterative pipeline per task
denoise_*.py            denoising step
run_sde_*.py            training step
run_sim_*.py            simulation step
```

## License

MIT, see `LICENSE`.
