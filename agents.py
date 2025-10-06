import numpy as np
import random

class QLearningAgent:
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.9, 
                 exploration_rate=1.0, exploration_decay=0.995, min_exploration=0.01):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration = min_exploration
        self.q_table = {}
    
    def get_q_value(self, state, action):
        return self.q_table.get((state, action), 0.0)
    
    def choose_action(self, state):
        if random.random() < self.exploration_rate:
            return random.randint(0, self.action_size - 1)
        else:
            q_values = [self.get_q_value(state, a) for a in range(self.action_size)]
            return np.argmax(q_values)
    
    def update(self, state, action, reward, next_state, done):
        current_q = self.get_q_value(state, action)
        
        if done:
            target = reward
        else:
            next_q_values = [self.get_q_value(next_state, a) for a in range(self.action_size)]
            target = reward + self.discount_factor * np.max(next_q_values)
        
        new_q = current_q + self.learning_rate * (target - current_q)
        self.q_table[(state, action)] = new_q
    
    def decay_exploration(self):
        self.exploration_rate = max(self.min_exploration, 
                                   self.exploration_rate * self.exploration_decay)