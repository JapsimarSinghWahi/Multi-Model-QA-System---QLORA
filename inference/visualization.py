import matplotlib.pyplot as plt
import numpy as np
from typing import Dict

def plot_performance_metrics(metrics: Dict[str, float], output_path: str = 'performance_metrics.png'):
    """Plot performance metrics including timing and accuracy metrics.
    
    Args:
        metrics: Dictionary containing average metrics
        output_path: Path to save the plot
    """
    if not metrics:
        return
        
    # Create figure with multiple subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))
    
    # Plot timing metrics
    timing_metrics = ['avg_router_time', 'avg_model_time', 'avg_total_time']
    y_pos = np.arange(len(timing_metrics))
    timing_values = [metrics.get(m, 0) for m in timing_metrics]
    
    ax1.barh(y_pos, timing_values, align='center')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([m.replace('avg_', '').replace('_', ' ').title() for m in timing_metrics])
    ax1.set_xlabel('Time (seconds)')
    ax1.set_title('Average Timing Metrics')
    
    # Plot accuracy metrics
    accuracy_metrics = ['avg_bleu', 'avg_rouge1', 'avg_rouge2', 'avg_rougeL']
    accuracy_values = []
    valid_metrics = []
    
    for m in accuracy_metrics:
        if m in metrics:
            accuracy_values.append(metrics[m])
            valid_metrics.append(m)
    
    if accuracy_values:
        y_pos = np.arange(len(valid_metrics))
        ax2.barh(y_pos, accuracy_values, align='center')
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([m.replace('avg_', '').replace('_', ' ').title() for m in valid_metrics])
        ax2.set_xlabel('Score')
        ax2.set_title('Average Accuracy Metrics')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()