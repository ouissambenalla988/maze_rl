from environments import FixedGoalMaze
from agents import QLearningAgent
from utils import plot_training_results
import numpy as np

def train_fixed_goal_maze(size=10, episodes=1000):
    env = FixedGoalMaze(size=size)
    agent = QLearningAgent(state_size=2, action_size=4)
    
    episode_rewards = []
    episode_steps = []
    exploration_rates = []
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done and steps < 500:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
        
        agent.decay_exploration()
        
        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        exploration_rates.append(agent.exploration_rate)
        
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Épisode {episode + 1}, Reward Moyen: {avg_reward:.2f}, "
                  f"Steps: {steps}, Exploration: {agent.exploration_rate:.3f}")
    
    return episode_rewards, episode_steps, exploration_rates

if __name__ == "__main__":
    sizes = [5, 10, 15]
    
    for size in sizes:
        print(f"\n=== Entraînement Labyrinthe {size}x{size} - Objectif Fixe ===")
        rewards, steps, exploration = train_fixed_goal_maze(size=size, episodes=1000)
        plot_training_results(rewards, steps, exploration, f"Objectif Fixe {size}x{size}")