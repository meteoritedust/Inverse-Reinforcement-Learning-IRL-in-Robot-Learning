"""
Grid World Environment for Inverse Reinforcement Learning
Implements a customizable grid world with obstacles, rewards, and terminal states.
"""

import numpy as np
from enum import Enum
from typing import Tuple, List, Dict, Optional, Any


class Action(Enum):
    """Actions available in the grid world."""
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


class GridWorldEnv:
    """
    A customizable grid world environment.

    Attributes:
        grid_size (Tuple[int, int]): Size of the grid (rows, columns)
        obstacles (List[Tuple[int, int]]): Positions of obstacles
        terminal_states (Dict[Tuple[int, int], float]): Terminal states with their rewards
        start_state (Tuple[int, int]): Starting position
        reward_grid (np.ndarray): Reward for each state (excluding terminal rewards)
        noise (float): Probability of taking a random action instead of intended one
        current_state (Tuple[int, int]): Current state of the agent
    """

    def __init__(self,
                 grid_size: Tuple[int, int] = (5, 5),
                 obstacles: Optional[List[Tuple[int, int]]] = None,
                 terminal_states: Optional[Dict[Tuple[int, int], float]] = None,
                 start_state: Tuple[int, int] = (0, 0),
                 reward_grid: Optional[np.ndarray] = None,
                 noise: float = 0.1,
                 collision_penalty: float = 0.0):
        """
        Initialize the grid world environment.

        Args:
            grid_size: Size of the grid (rows, columns)
            obstacles: List of obstacle positions
            terminal_states: Dictionary mapping terminal states to their rewards
            start_state: Starting position
            reward_grid: Grid of rewards for non-terminal states
            noise: Probability of taking a random action
        """
        self.grid_size = grid_size
        self.rows, self.cols = grid_size

        # Set obstacles
        self.obstacles = obstacles if obstacles is not None else []

        # Set terminal states
        if terminal_states is None:
            # Default: bottom-right corner is terminal with reward +1
            self.terminal_states = {(self.rows-1, self.cols-1): 1.0}
        else:
            self.terminal_states = terminal_states

        # Set start state
        self.start_state = start_state
        self.current_state = start_state

        # Set reward grid
        if reward_grid is None:
            self.reward_grid = np.zeros(grid_size) - 0.01  # Small negative reward for non-terminal states
        else:
            self.reward_grid = reward_grid

        self.noise = noise
        self.collision_penalty = collision_penalty

        # Define action mapping
        self.action_map = {
            Action.UP: (-1, 0),
            Action.DOWN: (1, 0),
            Action.LEFT: (0, -1),
            Action.RIGHT: (0, 1)
        }

        # Validate configuration
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate environment configuration."""
        # Check start state is valid
        if not self._is_valid_state(self.start_state):
            raise ValueError(f"Start state {self.start_state} is invalid")

        # Check obstacles are valid
        for obs in self.obstacles:
            if not self._is_valid_state(obs):
                raise ValueError(f"Obstacle position {obs} is invalid")

        # Check terminal states are valid
        for term in self.terminal_states:
            if not self._is_valid_state(term):
                raise ValueError(f"Terminal state {term} is invalid")

        # Ensure start state is not obstacle or terminal
        if self.start_state in self.obstacles:
            raise ValueError("Start state cannot be an obstacle")
        if self.start_state in self.terminal_states:
            raise ValueError("Start state cannot be a terminal state")

    def _is_valid_state(self, state: Tuple[int, int]) -> bool:
        """Check if a state is within grid bounds."""
        row, col = state
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _is_obstacle(self, state: Tuple[int, int]) -> bool:
        """Check if a state is an obstacle."""
        return state in self.obstacles

    def _is_terminal(self, state: Tuple[int, int]) -> bool:
        """Check if a state is terminal."""
        return state in self.terminal_states

    def reset(self) -> Tuple[int, int]:
        """
        Reset environment to start state.

        Returns:
            Current state after reset
        """
        self.current_state = self.start_state
        return self.current_state

    def step(self, action: Action) -> Tuple[Tuple[int, int], float, bool, Dict[str, Any]]:
        """
        Take a step in the environment.

        Args:
            action: Action to take

        Returns:
            next_state: Next state
            reward: Reward received
            done: Whether episode is terminated
            info: Additional information
        """
        # Apply noise: with probability noise, take random action
        if np.random.random() < self.noise:
            action = np.random.choice(list(Action))

        # Get movement
        drow, dcol = self.action_map[action]
        row, col = self.current_state
        next_row, next_col = row + drow, col + dcol

        attempted_state = (next_row, next_col)
        invalid_move = (not self._is_valid_state(attempted_state)) or self._is_obstacle(attempted_state)
        next_state = attempted_state
        if invalid_move:
            next_state = self.current_state

        # Check if terminal
        done = self._is_terminal(next_state)

        # Get reward
        if done:
            reward = self.terminal_states[next_state]
        else:
            reward = self.reward_grid[next_state]
            if invalid_move:
                reward += self.collision_penalty

        previous_state = self.current_state
        self.current_state = next_state

        info = {
            "hit_boundary": invalid_move and not done,
            "state_changed": next_state != previous_state
        }

        return next_state, reward, done, info

    def get_state_features(self, state: Tuple[int, int]) -> np.ndarray:
        """
        Extract features for a given state.
        Simple one-hot encoding of state position.

        Args:
            state: State to extract features from

        Returns:
            Feature vector for the state
        """
        features = np.zeros(self.rows * self.cols)
        idx = state[0] * self.cols + state[1]
        features[idx] = 1.0
        return features

    def get_all_states(self) -> List[Tuple[int, int]]:
        """Get list of all valid states (excluding obstacles)."""
        states = []
        for r in range(self.rows):
            for c in range(self.cols):
                state = (r, c)
                if not self._is_obstacle(state):
                    states.append(state)
        return states

    def get_transition_probability(self,
                                   state: Tuple[int, int],
                                   action: Action,
                                   next_state: Tuple[int, int]) -> float:
        """
        Get transition probability P(next_state | state, action).

        Args:
            state: Current state
            action: Action taken
            next_state: Next state

        Returns:
            Transition probability
        """
        if self._is_terminal(state):
            return 0.0

        # Deterministic part
        drow, dcol = self.action_map[action]
        row, col = state
        intended_next = (row + drow, col + dcol)

        # Check if intended next state is valid and not obstacle
        if not self._is_valid_state(intended_next) or self._is_obstacle(intended_next):
            intended_next = state

        # With noise, all actions are equally likely
        if intended_next == next_state:
            return 1 - self.noise + self.noise / len(Action)
        else:
            # Check if next_state could be reached by a different action due to noise
            for a in Action:
                if a == action:
                    continue
                drow2, dcol2 = self.action_map[a]
                alt_next = (row + drow2, col + dcol2)
                if not self._is_valid_state(alt_next) or self._is_obstacle(alt_next):
                    alt_next = state
                if alt_next == next_state:
                    return self.noise / len(Action)
            return 0.0

    def render(self) -> None:
        """Render the current grid world state."""
        grid = np.full(self.grid_size, ' ', dtype=str)

        # Mark obstacles
        for (r, c) in self.obstacles:
            grid[r, c] = 'X'

        # Mark terminal states
        for (r, c), reward in self.terminal_states.items():
            grid[r, c] = '+' if reward > 0 else '-' if reward < 0 else '0'

        # Mark current state
        r, c = self.current_state
        if grid[r, c] == ' ':
            grid[r, c] = 'A'
        else:
            grid[r, c] = '*'

        # Mark start state
        sr, sc = self.start_state
        if (sr, sc) != (r, c) and grid[sr, sc] == ' ':
            grid[sr, sc] = 'S'

        # Print grid
        print("+" + "-" * (2 * self.cols + 1) + "+")
        for r in range(self.rows):
            row_str = "| " + " ".join(grid[r, :]) + " |"
            print(row_str)
        print("+" + "-" * (2 * self.cols + 1) + "+")
        print(f"Legend: A=Agent, S=Start, X=Obstacle, +=Positive Terminal, -=Negative Terminal")


def create_default_gridworld() -> GridWorldEnv:
    """
    Create a default grid world for testing.

    Returns:
        Default grid world environment
    """
    # 5x5 grid
    grid_size = (5, 5)

    # Some obstacles
    obstacles = [(1, 1), (2, 2), (3, 1)]

    # Terminal state at bottom-right with positive reward
    terminal_states = {(4, 4): 1.0}

    # Start at top-left
    start_state = (0, 0)

    # Small negative reward for non-terminal states
    reward_grid = np.full(grid_size, -0.01)

    return GridWorldEnv(
        grid_size=grid_size,
        obstacles=obstacles,
        terminal_states=terminal_states,
        start_state=start_state,
        reward_grid=reward_grid,
        noise=0.1
    )


if __name__ == "__main__":
    # Test the environment
    env = create_default_gridworld()
    print("Default Grid World Environment")
    print(f"Grid size: {env.grid_size}")
    print(f"Number of states: {len(env.get_all_states())}")
    print(f"Terminal states: {env.terminal_states}")
    print("\nInitial state:")
    env.render()

    # Take some random steps
    print("\nTaking random steps...")
    env.reset()
    for i in range(10):
        action = np.random.choice(list(Action))
        next_state, reward, done, info = env.step(action)
        print(f"Step {i+1}: Action={action.name}, State={next_state}, Reward={reward:.3f}, Done={done}")
        if done:
            break
    print("\nFinal state:")
    env.render()
