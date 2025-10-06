import matplotlib.pyplot as plt
import numpy as np

def plot_training_results(rewards, steps, exploration_rates, title):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Récompenses
    axes[0].plot(rewards, alpha=0.7)
    axes[0].set_title(f'{title} - Récompenses')
    axes[0].set_xlabel('Épisode')
    axes[0].set_ylabel('Récompense totale')
    axes[0].grid(True, alpha=0.3)
    
    # Pas par épisode
    axes[1].plot(steps, alpha=0.7, color='orange')
    axes[1].set_title(f'{title} - Pas par Épisode')
    axes[1].set_xlabel('Épisode')
    axes[1].set_ylabel('Nombre de pas')
    axes[1].grid(True, alpha=0.3)
    
    # Taux d'exploration
    axes[2].plot(exploration_rates, alpha=0.7, color='green')
    axes[2].set_title(f'{title} - Taux d\'Exploration')
    axes[2].set_xlabel('Épisode')
    axes[2].set_ylabel('Taux d\'exploration')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{title.lower().replace(" ", "_")}_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def smooth_data(data, window_size=50):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')