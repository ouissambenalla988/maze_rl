import matplotlib.pyplot as plt
import numpy as np
from main_fixed_goal import train_fixed_goal_maze
from main_moving_goal import train_moving_goal_maze

def run_comparison():
    sizes = [5, 10, 15]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    for i, size in enumerate(sizes):
        print(f"\n=== Comparaison pour taille {size}x{size} ===")
        
        # Entraînement objectif fixe
        print("Objectif fixe...")
        fixed_rewards, fixed_steps, fixed_exploration = train_fixed_goal_maze(size=size, episodes=500)
        
        # Entraînement objectif mobile
        print("Objectif mobile...")
        moving_rewards, moving_steps, moving_exploration, moving_success = train_moving_goal_maze(size=size, episodes=500)
        
        # Courbes de récompenses
        fixed_smooth = np.convolve(fixed_rewards, np.ones(50)/50, mode='valid')
        moving_smooth = np.convolve(moving_rewards, np.ones(50)/50, mode='valid')
        
        axes[0, i].plot(fixed_smooth, label='Objectif Fixe', alpha=0.7)
        axes[0, i].plot(moving_smooth, label='Objectif Mobile', alpha=0.7)
        axes[0, i].set_title(f'Récompenses - {size}x{size}')
        axes[0, i].set_xlabel('Épisode')
        axes[0, i].set_ylabel('Récompense')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # Courbes de pas
        fixed_steps_smooth = np.convolve(fixed_steps, np.ones(50)/50, mode='valid')
        moving_steps_smooth = np.convolve(moving_steps, np.ones(50)/50, mode='valid')
        
        axes[1, i].plot(fixed_steps_smooth, label='Objectif Fixe', alpha=0.7)
        axes[1, i].plot(moving_steps_smooth, label='Objectif Mobile', alpha=0.7)
        axes[1, i].set_title(f'Pas par Épisode - {size}x{size}')
        axes[1, i].set_xlabel('Épisode')
        axes[1, i].set_ylabel('Nombre de pas')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comparison_all_sizes.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    run_comparison()