# This script splits a dataset of .pkl files into training and evaluation sets.
import os
import pickle
import random
D3IL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root

def split_dataset(data_dir, train_ratio=0.9, max_files=1500):
    pkl_files = [f for f in os.listdir(data_dir) 
                 if f.endswith('.pkl') 
                 and f not in ['train_files.pkl', 'eval_files.pkl', 'train_files_sde.pkl', 'eval_files_sde.pkl']]
    
    random.shuffle(pkl_files)
    pkl_files = pkl_files[:max_files]  # Use only the first max_files files after shuffling
    split_idx = int(train_ratio * len(pkl_files))
    train_files = pkl_files[:split_idx]
    eval_files = pkl_files[split_idx:]

    with open(os.path.join(data_dir, 'train_files_sde.pkl'), 'wb') as f:
        pickle.dump(train_files, f)
    with open(os.path.join(data_dir, 'eval_files_sde.pkl'), 'wb') as f:
        pickle.dump(eval_files, f)

    print(f"Total files used: {len(pkl_files)}")
    print(f"Train files: {len(train_files)}")
    print(f"Eval files: {len(eval_files)}")

def split_dataset_from_txt(data_dir, txt_file, train_ratio=0.9, max_files=100):
    """
    Split dataset using filenames from a txt file.
    
    Args:
        data_dir: Directory containing .pkl files
        txt_file: Path to txt file containing filenames (one per line)
        train_ratio: Ratio of training data (default 0.9)
        max_files: Maximum number of files to use from txt file (default 100)
    """
    # Read filenames from txt file
    with open(txt_file, 'r') as f:
        # Read lines and strip whitespace/newlines
        filenames = [line.strip() for line in f if line.strip()]
    
    print(f"Found {len(filenames)} filenames in {txt_file}")
    
    # Take only first max_files
    filenames = filenames[:max_files]
    print(f"Using first {len(filenames)} files")
    
    # Add .pkl extension if not present and verify files exist
    pkl_files = []
    for name in filenames:
        # Add .pkl if not already there
        if not name.endswith('.pkl'):
            pkl_name = f"{name}.pkl"
        else:
            pkl_name = name
        
        # Check if file exists in data_dir
        full_path = os.path.join(data_dir, pkl_name)
        if os.path.exists(full_path):
            pkl_files.append(pkl_name)
        else:
            print(f"Warning: {pkl_name} not found in {data_dir}")
    
    print(f"Found {len(pkl_files)} valid files in directory")
    
    if len(pkl_files) == 0:
        print("Error: No valid files found!")
        return
    
    # Shuffle for randomness
    random.shuffle(pkl_files)
    
    # Split into train/eval
    split_idx = int(train_ratio * len(pkl_files))
    train_files = pkl_files[:split_idx]
    eval_files = pkl_files[split_idx:]
    
    # Save file lists
    with open(os.path.join(data_dir, 'train_files_sde.pkl'), 'wb') as f:
        pickle.dump(train_files, f)
    with open(os.path.join(data_dir, 'eval_files_sde.pkl'), 'wb') as f:
        pickle.dump(eval_files, f)
    
    print(f"\nDataset split complete:")
    print(f"  Total files used: {len(pkl_files)}")
    print(f"  Train files: {len(train_files)} ({len(train_files)/len(pkl_files)*100:.1f}%)")
    print(f"  Eval files: {len(eval_files)} ({len(eval_files)/len(pkl_files)*100:.1f}%)")
    print(f"  Saved to: {data_dir}")
    
    # Print file names chosen
    print(f"\nTrain files ({len(train_files)}):")
    for i, fname in enumerate(train_files, 1):
        print(f"  {i:3d}. {fname}")
    
    print(f"\nEval files ({len(eval_files)}):")
    for i, fname in enumerate(eval_files, 1):
        print(f"  {i:3d}. {fname}")
    
if __name__ == "__main__":

    data_dir = f"{D3IL_ROOT}/environments/dataset/data/aligning/all_data/split_modes/success_imbalance"
    split_dataset(data_dir, train_ratio=0.9, max_files=1500)
    # split_dataset_from_txt(data_dir, txt_file, train_ratio=0.9, max_files=100)