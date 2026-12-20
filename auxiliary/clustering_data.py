import pickle
import os
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objs as go
from plotly import tools
from plotly.subplots import make_subplots
import plotly.offline as py
D3IL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root

def calculate_metrics(data):
    """
    Calculate motion metrics from trajectory data using 3D Euclidean distance.
    
    Args:
        data (dict): Loaded pickle data containing robot trajectory
        
    Returns:
        dict: Dictionary of calculated metrics
    """
    # Extract robot positions
    robot_pos = data['robot']['des_c_pos']  # Shape: (T, 3) for x, y, z
    
    # Calculate velocity (first derivative)
    velocity = np.diff(robot_pos, axis=0)  # Shape: (T-1, 3)
    
    # Calculate acceleration (second derivative)
    acceleration = np.diff(velocity, axis=0)  # Shape: (T-2, 3)
    
    velocity_aligned = velocity[:-1] 
    cross_product = np.cross(velocity_aligned, acceleration)
    
    # Calculate jerk (third derivative)
    jerk = np.diff(acceleration, axis=0)  # Shape: (T-3, 3)
    
    # Path length: sum of 3D Euclidean distances between consecutive positions
    # ||v_t|| = sqrt(vx² + vy² + vz²) for each timestep, then sum
    path_length = np.sum(np.linalg.norm(velocity, axis=1)**2)
    
    # Jerk: sum of squared 3D Euclidean jerk magnitudes
    # ||j_t||² = (sqrt(jx² + jy² + jz²))² for each timestep, then sum
    carte_jerk = np.sum(np.linalg.norm(jerk, axis=1)**2)
    
    numerator = np.linalg.norm(cross_product, axis=1)
    denominator = np.linalg.norm(velocity_aligned, axis=1)**3
    carte_curv = numerator / (denominator + 1e-8)  # Avoid division by zero
    carte_curv = np.sum(carte_curv)

    # Aggregate metrics
    metrics = {
        'carte_jerk': carte_jerk,
        'carte_path': path_length,
        'carte_curv': carte_curv,
    }
    
    return metrics

def load_dataset_with_names(directory):
    """
    Load all .pkl files from a directory and create a list with environment names.
    
    Args:
        directory (str): Path to directory containing .pkl files
        
    Returns:
        list: List of dictionaries with 'name' field and data
    """
    dataset_list = []
    
    # Get all .pkl files
    pkl_files = sorted([f for f in os.listdir(directory) if f.endswith('.pkl')])
    print(f"Found {len(pkl_files)} pickle files in {directory}\n")
    
    for i, filename in enumerate(pkl_files):
        if i % 50 == 0:
            print(f"Processing file {i}/{len(pkl_files)}")
        
        file_path = os.path.join(directory, filename)
        
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            # Extract name (remove .pkl extension)
            env_name = filename.replace('.pkl', '')
            
            metrics = calculate_metrics(data)

            # Create entry
            entry = {
                'name': env_name,
                'metrics': metrics,
                'data': data  # Store full data for later processing
            }
            
            dataset_list.append(entry)
            
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            continue
    
    print(f"\n Successfully loaded {len(dataset_list)} environments")
    
    return dataset_list


if __name__ == "__main__":
    # Example usage
    directory = f"{D3IL_ROOT}/environments/dataset/data/aligning/all_data/state"
    # Load dataset
    dataset_list = load_dataset_with_names(directory)
    
    X = np.array([
        [
            entry['metrics']['carte_jerk'],
            entry['metrics']['carte_path'],
            entry['metrics']['carte_curv']
        ]
        for entry in dataset_list
    ])

    print(f"\n Feature matrix shape: {X.shape}")  # e.g., (100, 3)
    print(f"Raw values (first 3 trajectories):")
    print(X[:3])
    
    print(f"\nAverage Cartesian Path (all trajectories): {X[:, 1].mean():.3f}")
    print(f"\nAverage Cartesian Curvature (all trajectories): {X[:, 2].mean():.3f}")
    print(f"\nAverage Cartesian Jerk (all trajectories): {X[:, 0].mean():.3f}")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"\n After normalization:")
    print(f"Mean: {X_scaled.mean(axis=0)}")  # Should be [0, 0, 0]
    print(f"Std:  {X_scaled.std(axis=0)}")   # Should be [1, 1, 1]
    print(f"Scaled values (first 3 trajectories):")
    print(X_scaled[:3])

    # WCSS = []
    # for i in range(1, 11):
    #     model = KMeans(n_clusters=i, init = 'k-means++')
    #     model.fit(X_scaled)
    #     WCSS.append(model.inertia_)

    # fig = plt.figure(figsize=(8, 5))
    # plt.plot(range(1, 11), WCSS, marker='o', linestyle='--')
    # plt.xticks(np.arange(11))
    # plt.title('Elbow Method for Optimal k')
    # plt.xlabel('Number of clusters (k)')
    # plt.ylabel('WCSS')
    # plt.show()

    n_cluster = 2
    model = KMeans(n_clusters=n_cluster, init='k-means++', max_iter=300, n_init=10, random_state=0)
    y_cluster = model.fit_predict(X_scaled)


    for i, entry in enumerate(dataset_list):
        entry['cluster'] = int(y_cluster[i])
    cluster_0_files = [entry['name'] for entry in dataset_list if entry['cluster'] == 0]
    cluster_1_files = [entry['name'] for entry in dataset_list if entry['cluster'] == 1]

    print(f"\nClustering Results:")
    print(f"=" * 60)
    print(f"Cluster 0: {len(cluster_0_files)} files")
    print(f"Cluster 1: {len(cluster_1_files)} files")
    
    # Calculate per-cluster average cartesian paths
    cluster_0_avg_path = X[y_cluster == 0, 1].mean()
    cluster_1_avg_path = X[y_cluster == 1, 1].mean()
    print(f"\nAverage Cartesian Path by Cluster:")
    print(f"   Cluster 0: {cluster_0_avg_path:.3f}")
    print(f"   Cluster 1: {cluster_1_avg_path:.3f}")

    # After line 167, add this simple check:

    print(f"\n{'='*70}")
    print(f"CHECKING Z-SCORES")
    print(f"{'='*70}")

    # Get indices for each cluster
    cluster_0_idx = np.where(y_cluster == 0)[0]
    cluster_1_idx = np.where(y_cluster == 1)[0]

    # Print first 5 from Cluster 0
    print(f"\nCLUSTER 0 (first 5 trajectories):")
    print(f"{'Name':<20} {'Jerk_Z':>10} {'Path_Z':>10} {'Curv_Z':>10}")
    print("-" * 55)
    for idx in cluster_0_idx[:5]:
        name = dataset_list[idx]['name']
        print(f"{name:<20} {X_scaled[idx, 0]:>10.3f} {X_scaled[idx, 1]:>10.3f} {X_scaled[idx, 2]:>10.3f}")

    # Print first 5 from Cluster 1
    print(f"\nCLUSTER 1 (first 5 trajectories):")
    print(f"{'Name':<20} {'Jerk_Z':>10} {'Path_Z':>10} {'Curv_Z':>10}")
    print("-" * 55)
    for idx in cluster_1_idx[:5]:
        name = dataset_list[idx]['name']
        print(f"{name:<20} {X_scaled[idx, 0]:>10.3f} {X_scaled[idx, 1]:>10.3f} {X_scaled[idx, 2]:>10.3f}")

    # Print cluster means
    print(f"\nCluster Means:")
    print(f"Cluster 0: Jerk={X_scaled[cluster_0_idx, 0].mean():.3f}, Path={X_scaled[cluster_0_idx, 1].mean():.3f}, Curv={X_scaled[cluster_0_idx, 2].mean():.3f}")
    print(f"Cluster 1: Jerk={X_scaled[cluster_1_idx, 0].mean():.3f}, Path={X_scaled[cluster_1_idx, 1].mean():.3f}, Curv={X_scaled[cluster_1_idx, 2].mean():.3f}")

    output_dir = f"{D3IL_ROOT}/Analysis/SDE/avoiding_clusters"
    os.makedirs(output_dir, exist_ok=True) 
    cluster_0_path = os.path.join(output_dir, 'cluster_0_files.txt')
    cluster_1_path = os.path.join(output_dir, 'cluster_1_files.txt')

    # Save to text files
    with open(cluster_0_path, 'w') as f:
        for filename in cluster_0_files:
            f.write(f"{filename}\n")

    with open(cluster_1_path, 'w') as f:
        for filename in cluster_1_files:
            f.write(f"{filename}\n")
    
    print(f"\nFile lists saved to:")
    print(f"  - {cluster_0_path}")
    print(f"  - {cluster_1_path}")

    plt.figure(figsize=(8, 6))
    sns.countplot(x=y_cluster)  # Add x= 
    plt.title('Cluster Distribution')
    plt.xlabel('Cluster')
    plt.ylabel('Count')
    plt.show()

    # Extract z-scores for all metrics
    carte_jerk_zscore = X_scaled[:, 0]
    carte_path_zscore = X_scaled[:, 1]
    carte_curv_zscore = X_scaled[:, 2]

    # Separate by cluster
    cluster_0_jerk = carte_jerk_zscore[y_cluster == 0]
    cluster_1_jerk = carte_jerk_zscore[y_cluster == 1]

    cluster_0_path = carte_path_zscore[y_cluster == 0]
    cluster_1_path = carte_path_zscore[y_cluster == 1]

    cluster_0_curv = carte_curv_zscore[y_cluster == 0]
    cluster_1_curv = carte_curv_zscore[y_cluster == 1]

    # Create figure with box plots only
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Carte Jerk
    axes[0].boxplot([cluster_0_jerk, cluster_1_jerk], labels=['Cluster 0', 'Cluster 1'])
    axes[0].set_ylabel('Z-score')
    axes[0].set_title('Carte Jerk')
    axes[0].grid(True, alpha=0.3)

    # Carte Path
    axes[1].boxplot([cluster_0_path, cluster_1_path], labels=['Cluster 0', 'Cluster 1'])
    axes[1].set_ylabel('Z-score')
    axes[1].set_title('Carte Path')
    axes[1].grid(True, alpha=0.3)

    # Carte Curvature
    axes[2].boxplot([cluster_0_curv, cluster_1_curv], labels=['Cluster 0', 'Cluster 1'])
    axes[2].set_ylabel('Z-score')
    axes[2].set_title('Carte Curvature')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('metrics_boxplot_comparison.png', dpi=300)
    print("\n Plot saved to: metrics_boxplot_comparison.png")
    plt.show()

