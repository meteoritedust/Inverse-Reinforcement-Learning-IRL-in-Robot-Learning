"""
Trajectory Generator for Expert Demonstrations
Generates trajectories from a policy (expert or random) in the grid world.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional, Callable
from collections import defaultdict

from environment.gridworld_env import GridWorldEnv, Action


class Trajectory:
    """
    A trajectory (sequence of state-action pairs).

    Attributes:
        states (List[Tuple[int, int]]): Sequence of states
        actions (List[Action]): Sequence of actions
        rewards (List[float]): Sequence of rewards
        features (List[np.ndarray]): Sequence of feature vectors
    """

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.features = []

    def add_step(self, state: Tuple[int, int], action: Action, reward: float, features: np.ndarray) -> None:
        """Add a step to the trajectory."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.features.append(features)

    def length(self) -> int:
        """Get length of trajectory."""
        return len(self.states)

    def get_total_reward(self) -> float:
        """Get total reward of trajectory."""
        return sum(self.rewards)

    def get_state_action_pairs(self) -> List[Tuple[Tuple[int, int], Action]]:
        """Get list of state-action pairs."""
        return list(zip(self.states, self.actions))

    def __repr__(self) -> str:
        return f"Trajectory(length={self.length()}, total_reward={self.get_total_reward():.2f})"


class TrajectoryGenerator:
    """
    Generates trajectories from a policy.

    Attributes:
        env (GridWorldEnv): Grid world environment
        policy (Callable): Policy function mapping state to action probabilities
        max_steps (int): Maximum steps per trajectory
    """

    def __init__(self,
                 env: GridWorldEnv,
                 policy: Optional[Callable[[Tuple[int, int]], Dict[Action, float]]] = None,
                 max_steps: int = 100):
        """
        Initialize trajectory generator.

        Args:
            env: Grid world environment
            policy: Policy function returning action probabilities for a given state.
                    If None, uses random policy.
            max_steps: Maximum steps per trajectory
        """
        self.env = env
        self.max_steps = max_steps

        if policy is None:
            self.policy = self._random_policy
        else:
            self.policy = policy

    def _random_policy(self, state: Tuple[int, int]) -> Dict[Action, float]:
        """Random policy: equal probability for all actions."""
        return {action: 0.25 for action in Action}

    def generate_trajectory(self,
                            start_state: Optional[Tuple[int, int]] = None,
                            deterministic: bool = False) -> Trajectory:
        """
        Generate a single trajectory.

        Args:
            start_state: Starting state (if None, uses env's start state)
            deterministic: If True, always take highest probability action.
                           If False, sample from policy.

        Returns:
            Generated trajectory
        """
        # Reset environment
        if start_state is None:
            state = self.env.reset()
        else:
            self.env.current_state = start_state
            state = start_state

        trajectory = Trajectory()

        done = False
        steps = 0

        while not done and steps < self.max_steps:
            # Get action probabilities from policy
            action_probs = self.policy(state)

            # Select action
            if deterministic:
                action = max(action_probs.items(), key=lambda x: x[1])[0]
            else:
                actions = list(action_probs.keys())
                probs = list(action_probs.values())
                action = np.random.choice(actions, p=probs)

            # Take step in environment
            next_state, reward, done, info = self.env.step(action)

            # Get state features
            features = self.env.get_state_features(state)

            # Add to trajectory
            trajectory.add_step(state, action, reward, features)

            # Update state
            state = next_state
            steps += 1

        # Add final state features if not done due to max steps
        if not done and steps == self.max_steps:
            features = self.env.get_state_features(state)
            trajectory.add_step(state, None, 0.0, features)  # No action at final state

        return trajectory

    def generate_trajectories(self,
                              n_trajectories: int,
                              start_state: Optional[Tuple[int, int]] = None,
                              deterministic: bool = False) -> List[Trajectory]:
        """
        Generate multiple trajectories.

        Args:
            n_trajectories: Number of trajectories to generate
            start_state: Starting state (if None, uses env's start state)
            deterministic: If True, always take highest probability action.

        Returns:
            List of generated trajectories
        """
        trajectories = []
        for i in range(n_trajectories):
            trajectory = self.generate_trajectory(start_state, deterministic)
            trajectories.append(trajectory)
        return trajectories

    def generate_expert_trajectories(self,
                                     n_trajectories: int,
                                     expert_reward: np.ndarray,
                                     temperature: float = 1.0,
                                     discount: float = 0.9) -> List[Trajectory]:
        """
        Generate trajectories from an expert policy derived from a reward function.

        Args:
            n_trajectories: Number of trajectories to generate
            expert_reward: Reward function (grid-sized array)
            temperature: Temperature for softmax policy (higher = more random)
            discount: Discount factor for value iteration

        Returns:
            List of expert trajectories
        """
        # Compute optimal policy via value iteration
        policy = self._compute_optimal_policy(expert_reward, discount, temperature)

        # Generate trajectories using this policy
        expert_generator = TrajectoryGenerator(self.env, policy, self.max_steps)
        return expert_generator.generate_trajectories(n_trajectories, deterministic=False)

    def _compute_optimal_policy(self,
                                reward_grid: np.ndarray,
                                discount: float,
                                temperature: float = 1.0) -> Callable[[Tuple[int, int]], Dict[Action, float]]:
        """
        Compute optimal policy using value iteration.

        Args:
            reward_grid: Reward function
            discount: Discount factor
            temperature: Temperature for softmax

        Returns:
            Policy function
        """
        rows, cols = self.env.grid_size
        values = np.zeros((rows, cols))
        policy = np.zeros((rows, cols, len(Action)))

        # Value iteration - scale iterations with grid size
        max_iterations = max(200, rows * cols * 3)
        for _ in range(max_iterations):
            delta = 0
            for r in range(rows):
                for c in range(cols):
                    state = (r, c)

                    # Skip obstacles and terminal states
                    if self.env._is_obstacle(state) or self.env._is_terminal(state):
                        continue

                    # Compute Q-values for all actions
                    q_values = []
                    for action in Action:
                        q = 0
                        # Consider all possible next states due to noise
                        for next_r in range(rows):
                            for next_c in range(cols):
                                next_state = (next_r, next_c)
                                prob = self.env.get_transition_probability(state, action, next_state)
                                if prob > 0:
                                    reward = self.env.terminal_states.get(next_state,
                                                                          reward_grid[next_state])
                                    q += prob * (reward + discount * values[next_state])
                        q_values.append(q)

                    # Convert to probabilities using softmax
                    if temperature > 0:
                        exp_q = np.exp(np.array(q_values) / temperature)
                        action_probs = exp_q / exp_q.sum()
                    else:
                        # Deterministic: choose max
                        action_probs = np.zeros(len(Action))
                        action_probs[np.argmax(q_values)] = 1.0

                    # Update policy
                    policy[r, c] = action_probs

                    # Update value
                    new_value = np.dot(q_values, action_probs)
                    delta = max(delta, abs(new_value - values[r, c]))
                    values[r, c] = new_value

            if delta < 1e-4:
                break

        # Create policy function
        def policy_func(state: Tuple[int, int]) -> Dict[Action, float]:
            r, c = state
            return {action: policy[r, c, i] for i, action in enumerate(Action)}

        return policy_func


def create_random_policy(env: GridWorldEnv) -> Callable[[Tuple[int, int]], Dict[Action, float]]:
    """Create a random policy."""
    def random_policy(state: Tuple[int, int]) -> Dict[Action, float]:
        return {action: 0.25 for action in Action}
    return random_policy


def create_goal_oriented_policy(env: GridWorldEnv,
                                goal_state: Tuple[int, int],
                                noise: float = 0.1) -> Callable[[Tuple[int, int]], Dict[Action, float]]:
    """
    Create a simple goal-oriented policy that moves towards the goal.

    Args:
        env: Grid world environment
        goal_state: Goal state to move towards
        noise: Probability of taking random action

    Returns:
        Goal-oriented policy function
    """
    def goal_policy(state: Tuple[int, int]) -> Dict[Action, float]:
        if state == goal_state:
            return {action: 0.25 for action in Action}

        # Determine optimal action to move towards goal
        sr, sc = state
        gr, gc = goal_state

        optimal_actions = []
        if gr < sr:
            optimal_actions.append(Action.UP)
        elif gr > sr:
            optimal_actions.append(Action.DOWN)
        if gc < sc:
            optimal_actions.append(Action.LEFT)
        elif gc > sc:
            optimal_actions.append(Action.RIGHT)

        if not optimal_actions:
            # Already at goal
            return {action: 0.25 for action in Action}

        # Assign probabilities
        prob_optimal = 1.0 - noise
        prob_random = noise / len(Action)

        action_probs = {action: prob_random for action in Action}
        for action in optimal_actions:
            action_probs[action] += prob_optimal / len(optimal_actions)

        return action_probs

    return goal_policy


def compute_feature_expectations(trajectories: List[Trajectory],
                                 discount: float = 0.9) -> np.ndarray:
    """
    Compute feature expectations from trajectories.

    Args:
        trajectories: List of trajectories
        discount: Discount factor

    Returns:
        Feature expectations vector
    """
    if not trajectories:
        return np.array([])

    # Get feature dimension from first trajectory
    feature_dim = trajectories[0].features[0].shape[0]
    feature_expectations = np.zeros(feature_dim)

    for trajectory in trajectories:
        discount_factor = 1.0
        for features in trajectory.features:
            feature_expectations += discount_factor * features
            discount_factor *= discount

    # Normalize by number of trajectories (moved outside loop to fix bug)
    feature_expectations /= len(trajectories)

    return feature_expectations


def compute_state_visitation_frequencies(trajectories: List[Trajectory],
                                         grid_size: Tuple[int, int]) -> np.ndarray:
    """
    Compute state visitation frequencies from trajectories.

    Args:
        trajectories: List of trajectories
        grid_size: Size of the grid

    Returns:
        State visitation frequency matrix
    """
    rows, cols = grid_size
    visitation = np.zeros((rows, cols))

    total_steps = 0
    for trajectory in trajectories:
        for state in trajectory.states:
            r, c = state
            visitation[r, c] += 1
            total_steps += 1

    if total_steps > 0:
        visitation /= total_steps

    return visitation


if __name__ == "__main__":
    # Test trajectory generation
    from environment.gridworld_env import create_default_gridworld

    env = create_default_gridworld()
    print("Testing Trajectory Generator")
    print(f"Environment: {env.grid_size} grid")

    # Generate random trajectories
    generator = TrajectoryGenerator(env, max_steps=50)
    trajectories = generator.generate_trajectories(5)

    print(f"\nGenerated {len(trajectories)} trajectories:")
    for i, traj in enumerate(trajectories):
        print(f"Trajectory {i+1}: {traj}")

    # Compute feature expectations
    if trajectories:
        feature_exp = compute_feature_expectations(trajectories)
        print(f"\nFeature expectations dimension: {feature_exp.shape}")
        print(f"Feature expectations sum: {feature_exp.sum():.3f}")

    # Test expert trajectory generation
    print("\nGenerating expert trajectories...")
    expert_reward = np.zeros(env.grid_size)
    expert_reward[4, 4] = 1.0  # Goal at bottom-right

    expert_trajs = generator.generate_expert_trajectories(
        n_trajectories=3,
        expert_reward=expert_reward,
        temperature=0.5,
        discount=0.9
    )

    for i, traj in enumerate(expert_trajs):
        print(f"Expert Trajectory {i+1}: {traj}")