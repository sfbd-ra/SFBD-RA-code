"""
Pipeline automation with batch support: denoise -> train -> simulate (repeat N times, M batches)
Usage: python master_script.py --iterations 6 --batches 3 --sigma 0.002 --gmm_sigma 0.002
"""

import subprocess
import argparse
import os
from datetime import datetime

def run(cmd):
    """Run command and exit if it fails"""
    print(f"\n{'='*60}\n{cmd}\n{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"ERROR: Failed: {cmd}")
        exit(1)
    print(f"Done\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=4, help="Number of iterations per batch")
    parser.add_argument('--batches', type=int, default=1, help="Number of batches to run")
    parser.add_argument('--sigma', type=float, default=0.002)
    parser.add_argument('--gmm_sigma', type=float, default=0.002)
    parser.add_argument('--start', type=int, default=1, help="Iteration number to start from (within batch)")
    args = parser.parse_args()

    # Overall pipeline start
    print(f"\n{'#'*60}")
    print(f"MASTER PIPELINE: {args.batches} batches x {args.iterations} iterations")
    print(f"{'#'*60}")
    print(f"Sigma: {args.sigma}, GMM Sigma: {args.gmm_sigma}\n")

    results_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"Analysis/SDE/results/GMM/sigma{args.sigma}/GMM{args.gmm_sigma}"
    )

    # Loop through batches
    for batch_num in range(1, args.batches + 1):
        print(f"\n{'#'*60}\nBATCH {batch_num}/{args.batches}\n{'#'*60}\n")
        
        # Loop through iterations within batch
        for i in range(args.start, args.iterations + 1):
            print(f"\n{'#'*60}\nITERATION {i}\n{'#'*60}")

            # run(f"python denoise_auto_3D.py iteration={i}")
            # run(f"python run_sde_auto_3D.py iteration={i}")
            # run(f"python run_sim_auto_3D.py iteration={i} batch={batch_num}")

            run(f"python denoise_automated.py iteration={i} sigma={args.sigma} gmm_sigma={args.gmm_sigma}")
            run(f"python run_sde_automated.py iteration={i} sigma={args.sigma} gmm_sigma={args.gmm_sigma}")
            run(f"python run_sim_automated.py iteration={i} sigma={args.sigma} gmm_sigma={args.gmm_sigma} batch={batch_num}")
        
            # run(f"python denoise_auto_transfer.py iteration={i} sigma={args.sigma} gmm_sigma={args.gmm_sigma}")
            # run(f"python run_sde_auto_transfer.py iteration={i} sigma={args.sigma} gmm_sigma={args.gmm_sigma}")
            # run(f"python run_sim_auto_transfer.py iteration={i} sigma={args.sigma} gmm_sigma={args.gmm_sigma} batch={batch_num}")

        print(f"\nBatch {batch_num} complete!")
    
    print(f"\n{'#'*60}")
    print(f"ALL {args.batches} BATCHES COMPLETE!")
    print(f"Results saved to: {results_dir}")
    print(f"{'#'*60}\n")

if __name__ == "__main__":
    main()