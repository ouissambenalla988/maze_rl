import numpy as np
import random

class FixedGoalMaze:
    def __init__(self, size=10):
        self.size = size
        self.maze = np.zeros((size, size))
        self.agent_pos = [0, 0]
        self.goal_pos = [size-1, size-1]
        self.actions = ['up', 'down', 'left', 'right']
        self._generate_obstacles()
    
    def _generate_obstacles(self):
        for i in range(self.size):
            for j in range(self.size):
                if random.random() < 0.2 and [i, j] != self.agent_pos and [i, j] != self.goal_pos:
                    self.maze[i, j] = 1
    
    def reset(self):
        self.agent_pos = [0, 0]
        return tuple(self.agent_pos)
    
    def step(self, action):
        new_pos = self.agent_pos.copy()
        
        if action == 0 and new_pos[0] > 0:  # up
            new_pos[0] -= 1
        elif action == 1 and new_pos[0] < self.size - 1:  # down
            new_pos[0] += 1
        elif action == 2 and new_pos[1] > 0:  # left
            new_pos[1] -= 1
        elif action == 3 and new_pos[1] < self.size - 1:  # right
            new_pos[1] += 1
        
        if self.maze[new_pos[0], new_pos[1]] == 0:
            self.agent_pos = new_pos
        
        if self.agent_pos == self.goal_pos:
            reward = 10
            done = True
        else:
            reward = -0.1
            done = False
        
        return tuple(self.agent_pos), reward, done

class MovingGoalMaze:
    def __init__(self, size=10):
        self.size = size
        self.maze = np.zeros((size, size))
        self.agent_pos = [0, 0]
        self.goal_pos = self._random_goal()
        self.actions = ['up', 'down', 'left', 'right']
        self._generate_obstacles()
    
    def _random_goal(self):
        return [random.randint(0, self.size-1), random.randint(0, self.size-1)]
    
    def reset(self):
        self.agent_pos = [0, 0]
        self.goal_pos = self._random_goal()
        while self.maze[self.goal_pos[0], self.goal_pos[1]] == 1:
            self.goal_pos = self._random_goal()
        return (*self.agent_pos, *self.goal_pos)
    
    def _generate_obstacles(self):
        for i in range(self.size):
            for j in range(self.size):
                if random.random() < 0.2 and [i, j] != self.agent_pos:
                    self.maze[i, j] = 1
    
    def step(self, action):
        new_pos = self.agent_pos.copy()
        
        if action == 0 and new_pos[0] > 0:  # up
            new_pos[0] -= 1
        elif action == 1 and new_pos[0] < self.size - 1:  # down
            new_pos[0] += 1
        elif action == 2 and new_pos[1] > 0:  # left
            new_pos[1] -= 1
        elif action == 3 and new_pos[1] < self.size - 1:  # right
            new_pos[1] += 1
        
        if self.maze[new_pos[0], new_pos[1]] == 0:
            self.agent_pos = new_pos
        
        distance = abs(self.agent_pos[0] - self.goal_pos[0]) + abs(self.agent_pos[1] - self.goal_pos[1])
        
        if self.agent_pos == self.goal_pos:
            reward = 10
            self.goal_pos = self._random_goal()
            while self.maze[self.goal_pos[0], self.goal_pos[1]] == 1:
                self.goal_pos = self._random_goal()
            done = False
        else:
            reward = -0.1 - distance * 0.01
            done = False
        
        return (*self.agent_pos, *self.goal_pos), reward, done