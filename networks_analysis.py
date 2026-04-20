import os
import re
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# Base directories
# -------------------------------------------------------------
BASE_DIR = "experiment_runs"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------
# Helper: Extract temperature from filename
# -------------------------------------------------------------
def extract_temperature_from_filename(fname: str) -> float:
    match = re.search(r"_(\d+(?:\.\d+)?)\.txt$", fname)
    return float(match.group(1)) if match else None

# -------------------------------------------------------------
# Analyze a single edge-list file (exact metrics)
# -------------------------------------------------------------
def analyze_edge_list(file_path: Path) -> dict:
    try:
        # Load graph
        G = nx.read_edgelist(str(file_path), nodetype=str, data=False)

        # Node/edge counts
        n, m = G.number_of_nodes(), G.number_of_edges()

        # Density
        density = nx.density(G)

        # Degree stats
        degs = [d for _, d in G.degree()]
        avg_deg = float(np.mean(degs)) if degs else 0.0
        max_deg = int(np.max(degs)) if degs else 0

        # Clustering (exact)
        clustering = nx.average_clustering(G) if n > 0 else 0.0

        # Average shortest-path (exact) on largest CC
        if n > 1:
            cc = max(nx.connected_components(G), key=len)
            subG = G.subgraph(cc)
            path_len = nx.average_shortest_path_length(subG) if subG.number_of_nodes() > 1 else 0.0
        else:
            path_len = float('nan')

        # Community & modularity: use greedy modularity communities for informative partitions
        if n > 0 and m > 0:
            communities = list(nx.algorithms.community.greedy_modularity_communities(G))
            modularity = nx.algorithms.community.modularity(G, communities)
        else:
            modularity = float('nan')

        # Metadata inference
        parts = file_path.parts
        if BASE_DIR in parts:
            idx = parts.index(BASE_DIR)
            run_name = parts[idx + 1]
            edge_dir = parts[idx + 3]
            prompt_type = edge_dir.replace('emo_edges_', '')
        else:
            run_name = None
            prompt_type = None

        temp = extract_temperature_from_filename(file_path.name)
        file_id = file_path.stem

        return {
            'run': run_name,
            'id': file_id,
            'prompt_type': prompt_type,
            'temperature': temp,
            'nodes': n,
            'edges': m,
            'density': density,
            'avg_deg': avg_deg,
            'max_deg': max_deg,
            'clustering': clustering,
            'path_len': path_len,
            'modularity': modularity
        }

    except Exception as e:
        logging.error(f"Error analyzing {file_path}: {e}", exc_info=True)
        return None

# -------------------------------------------------------------
# Visualization: Bar charts for metrics by temperature
# -------------------------------------------------------------
def create_visualizations(df: pd.DataFrame) -> Path:
    viz_dir = RESULTS_DIR / 'visualizations'
    viz_dir.mkdir(parents=True, exist_ok=True)

    metrics = ['nodes', 'edges', 'density', 'avg_deg', 'max_deg',
               'clustering', 'path_len', 'modularity']

    for prompt in df['prompt_type'].unique():
        sub = df[df['prompt_type'] == prompt].sort_values('temperature')
        labels = [str(t) for t in sub['temperature']]

        for metric in metrics:
            plt.figure()
            plt.bar(labels, sub[metric], alpha=0.7)
            plt.xlabel('Temperature')
            plt.ylabel(metric.replace('_', ' ').title())
            plt.title(f'{metric.replace("_", " ").title()} by Temp ({prompt})')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(viz_dir / f"{metric}_{prompt}.png", dpi=300)
            plt.close()

    return viz_dir

# -------------------------------------------------------------
# Main execution with progress reporting
# -------------------------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s:%(message)s')

    # Gather all files
    files = []
    for run_idx in range(1, 11):
        run_dir = Path(BASE_DIR) / f"run_{run_idx:02}"
        for pt in ['prompt_complex', 'prompt_vague']:
            d = run_dir / 'data' / f"emo_edges_{pt}"
            if d.is_dir():
                files.extend(d.glob('*_edge_list_*.txt'))

    total = len(files)
    if total == 0:
        logging.warning('No edge-list files found.')
        return
    print(f"Starting analysis of {total} files...")

    # Parallel processing with progress
    records = []
    max_workers = min(total, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(analyze_edge_list, fp): fp for fp in files}
        completed = 0
        for future in as_completed(futures):
            res = future.result()
            completed += 1
            fp = futures[future]
            if res:
                records.append(res)
            # Print progress bar
            print(f"\rProgress: [{completed:3d}/{total:3d}] files processed", end='')
    print()  # newline after progress

    df = pd.DataFrame(records)
    if df.empty:
        logging.warning('No metrics to save.')
        return

    # Save and visualize
    out_csv = RESULTS_DIR / 'network_metrics.csv'
    df.to_csv(out_csv, index=False)
    logging.info(f'Metrics saved to {out_csv}')

    viz_dir = create_visualizations(df)
    logging.info(f'Visualizations saved to {viz_dir}')

if __name__ == '__main__':
    main()
