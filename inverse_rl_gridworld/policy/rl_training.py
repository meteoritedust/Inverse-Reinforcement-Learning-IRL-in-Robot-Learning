"""
RL Policy Training with Recovered Rewards
Train reinforcement learning policies using reward functions recovered from IRL.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional, Callable
from collections import defaultdict
import warnings

from environment.gridworld_env import GridWorldEnv, Action


class RLPolicyTrainer:
    """
    Train RL policies using various algorithms.

    Attributes:
        env (GridWorldEnv): Grid world environment
        discount (float): Discount factor
        learning_rate (float): Learning rate for Q-learning
        epsilon (float): Exploration rate for epsilon-greedy
        n_episodes (int): Number of training episodes
    """

    def __init__(self,
                 env: GridWorldEnv,
                 discount: float = 0.9,
                 learning_rate: float = 0.1,
                 epsilon: float = 0.1,
                 n_episodes: int = 1000):
        """
        Initialize RL policy trainer.

        Args:
            env: Grid world environment
            discount: Discount factor
            learning_rate: Learning rate for Q-learning
            epsilon: Exploration rate
            n_episodes: Number of training episodes
        """
        self.env = env
        self.discount = discount
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.n_episodes = n_episodes

        # Get all states (excluding obstacles)
        self.states = self.env.get_all_states()
        self.n_states = len(self.states)

        # Map states to indices
        self.state_to_idx = {state: i for i, state in enumerate(self.states)}
        self.idx_to_state = {i: state for state, i in self.state_to_idx.items()}

        # Initialize Q-table
        self.n_actions = len(Action)
        self.Q = np.zeros((self.n_states, self.n_actions))

        # Store training history
        self.reward_history = []
        self.episode_lengths = []

    def _state_index(self, state: Tuple[int, int]) -> int:
        """Convert state to index."""
        return self.state_to_idx[state]

    def _action_index(self, action: Action) -> int:
        """Convert action to index."""
        return action.value

    def _index_to_action(self, action_idx: int) -> Action:
        """Convert index to action."""
        return list(Action)[action_idx]

    def value_iteration(self, reward_grid: np.ndarray) -> Dict[Tuple[int, int], Dict[Action, float]]:
        """
        Compute optimal policy using value iteration.

        Args:
            reward_grid: Reward function (grid-sized array)

        Returns:
            Optimal policy mapping states to action probabilities
        """
        n_states = self.n_states
        n_actions = self.n_actions

        # Convert reward grid to vector
        R = np.zeros(n_states)
        for state, idx in self.state_to_idx.items():
            R[idx] = reward_grid[state]

        # Precompute transition probabilities
        P = np.zeros((n_states, n_actions, n_states))
        for i, s in enumerate(self.states):
            for a_idx, action in enumerate(Action):
                for j, s_prime in enumerate(self.states):
                    prob = self.env.get_transition_probability(s, action, s_prime)
                    P[i, a_idx, j] = prob

        # Value iteration - scale iterations with state space size
        V = np.zeros(n_states)
        max_iterations = max(200, n_states * 3)
        for _ in range(max_iterations):
            delta = 0
            for i in range(n_states):
                # Skip terminal states
                if self.env._is_terminal(self.idx_to_state[i]):
                    continue

                # Compute Q-values
                q_values = np.zeros(n_actions)
                for a in range(n_actions):
                    q_values[a] = R[i] + self.discount * np.dot(P[i, a], V)

                new_v = np.max(q_values)
                delta = max(delta, abs(new_v - V[i]))
                V[i] = new_v

            if delta < 1e-6:
                break

        # Extract deterministic policy
        policy = {}
        for i, state in enumerate(self.states):
            if self.env._is_terminal(state):
                # Terminal state: uniform policy
                policy[state] = {action: 1.0 / n_actions for action in Action}
                continue

            # Compute Q-values
            q_values = np.zeros(n_actions)
            for a in range(n_actions):
                q_values[a] = R[i] + self.discount * np.dot(P[i, a], V)

            # Deterministic optimal action
            optimal_action_idx = np.argmax(q_values)
            action_dict = {action: 0.0 for action in Action}
            action_dict[self._index_to_action(optimal_action_idx)] = 1.0
            policy[state] = action_dict

        return policy

    def q_learning(self, reward_grid: np.ndarray) -> Dict[Tuple[int, int], Dict[Action, float]]:
        """
        Learn policy using Q-learning.

        Args:
            reward_grid: Reward function (grid-sized array)

        Returns:
            Learned policy mapping states to action probabilities
        """
        # Reset Q-table
        self.Q = np.zeros((self.n_states, self.n_actions))

        # Training
        for episode in range(self.n_episodes):
            # Reset environment
            state = self.env.reset()
            state_idx = self._state_index(state)

            done = False
            total_reward = 0
            steps = 0

            while not done and steps < 100:
                # Epsilon-greedy action selection
                if np.random.random() < self.epsilon:
                    action_idx = np.random.randint(self.n_actions)
                else:
                    action_idx = np.argmax(self.Q[state_idx])

                action = self._index_to_action(action_idx)

                # Take action
                next_state, reward, done, _ = self.env.step(action)
                next_state_idx = self._state_index(next_state)

                # Use provided reward grid (overriding environment reward)
                if not done:
                    reward = reward_grid[next_state]
                else:
                    # Terminal state reward from environment
                    pass

                # Q-learning update
                best_next_q = np.max(self.Q[next_state_idx])
                td_target = reward + self.discount * best_next_q
                td_error = td_target - self.Q[state_idx, action_idx]
                self.Q[state_idx, action_idx] += self.learning_rate * td_error

                # Update state
                state = next_state
                state_idx = next_state_idx

                total_reward += reward
                steps += 1

            # Record history
            self.reward_history.append(total_reward)
            self.episode_lengths.append(steps)

            # Decay epsilon
            self.epsilon *= 0.995

            # Print progress
            if episode % 100 == 0:
                avg_reward = np.mean(self.reward_history[-100:]) if len(self.reward_history) >= 100 else total_reward
                print(f"Episode {episode}: reward={total_reward:.2f}, avg_reward={avg_reward:.2f}, epsilon={self.epsilon:.3f}")

        # Extract policy from Q-values
        policy = self._q_to_policy(epsilon=0.0)  # Greedy policy
        return policy

    def _q_to_policy(self, epsilon: float = 0.0) -> Dict[Tuple[int, int], Dict[Action, float]]:
        """
        Convert Q-table to policy.

        Args:
            epsilon: Exploration rate (0 for greedy)

        Returns:
            Policy mapping states to action probabilities
        """
        policy = {}

        for i, state in enumerate(self.states):
            if epsilon > 0:
                # Epsilon-greedy policy
                action_probs = np.ones(self.n_actions) * epsilon / self.n_actions
                best_action = np.argmax(self.Q[i])
                action_probs[best_action] += 1 - epsilon
            else:
                # Greedy policy
                action_probs = np.zeros(self.n_actions)
                best_action = np.argmax(self.Q[i])
                action_probs[best_action] = 1.0

            # Convert to action dictionary
            action_dict = {}
            for a_idx, action in enumerate(Action):
                action_dict[action] = action_probs[a_idx]

            policy[state] = action_dict

        return policy

    def policy_iteration(self, reward_grid: np.ndarray) -> Dict[Tuple[int, int], Dict[Action, float]]:
        """
        Compute optimal policy using policy iteration.

        Args:
            reward_grid: Reward function

        Returns:
            Optimal policy
        """
        n_states = self.n_states
        n_actions = self.n_actions

        # Convert reward grid to vector
        R = np.zeros(n_states)
        for state, idx in self.state_to_idx.items():
            R[idx] = reward_grid[state]

        # Precompute transition probabilities
        P = np.zeros((n_states, n_actions, n_states))
        for i, s in enumerate(self.states):
            for a_idx, action in enumerate(Action):
                for j, s_prime in enumerate(self.states):
                    prob = self.env.get_transition_probability(s, action, s_prime)
                    P[i, a_idx, j] = prob

        # Initialize random policy
        policy = np.ones((n_states, n_actions)) / n_actions

        for iteration in range(20):  # Max policy iterations
            # Policy evaluation
            V = np.zeros(n_states)

            # Solve linear system: V = R + discount * P_pi * V
            # Rearrange: (I - discount * P_pi) * V = R
            P_pi = np.zeros((n_states, n_states))
            for i in range(n_states):
                for a in range(n_actions):
                    P_pi[i] += policy[i, a] * P[i, a]

            A = np.eye(n_states) - self.discount * P_pi
            V = np.linalg.solve(A, R)

            # Policy improvement
            policy_stable = True

            for i in range(n_states):
                # Skip terminal states
                if self.env._is_terminal(self.idx_to_state[i]):
                    continue

                # Compute Q-values
                q_values = np.zeros(n_actions)
                for a in range(n_actions):
                    q_values[a] = R[i] + self.discount * np.dot(P[i, a], V)

                # Greedy action
                greedy_action = np.argmax(q_values)

                # Check if policy changed
                old_action = np.argmax(policy[i])
                if greedy_action != old_action:
                    policy_stable = False

                # Update policy to greedy
                policy[i] = np.zeros(n_actions)
                policy[i, greedy_action] = 1.0

            if policy_stable:
                print(f"Policy iteration converged after {iteration + 1} iterations.")
                break

        # Convert to policy dictionary
        policy_dict = {}
        for i, state in enumerate(self.states):
            action_dict = {}
            for a_idx, action in enumerate(Action):
                action_dict[action] = policy[i, a_idx]
            policy_dict[state] = action_dict

        return policy_dict

    def evaluate_policy(self,
                        policy: Dict[Tuple[int, int], Dict[Action, float]],
                        reward_grid: np.ndarray,
                        n_episodes: int = 100,
                        max_steps: int = 100) -> Dict[str, float]:
        """
        Evaluate a policy.

        Args:
            policy: Policy to evaluate
            reward_grid: Reward function for evaluation
            n_episodes: Number of evaluation episodes
            max_steps: Maximum steps per episode

        Returns:
            Dictionary of evaluation metrics
        """
        total_rewards = []
        episode_lengths = []
        success_rate = 0

        for episode in range(n_episodes):
            state = self.env.reset()
            done = False
            total_reward = 0
            steps = 0

            while not done and steps < max_steps:
                # Get action from policy
                if state not in policy:
                    # State not in policy (shouldn't happen)
                    action = np.random.choice(list(Action))
                else:
                    # Sample action according to policy probabilities
                    action_probs = list(policy[state].values())
                    actions = list(policy[state].keys())
                    action = np.random.choice(actions, p=action_probs)

                # Take action
                next_state, reward, done, _ = self.env.step(action)

                # Use provided reward
                if not done:
                    reward = reward_grid[next_state]

                total_reward += reward
                steps += 1
                state = next_state

                # Check if reached terminal state
                if done:
                    success_rate += 1

            total_rewards.append(total_reward)
            episode_lengths.append(steps)

        metrics = {
            "mean_reward": np.mean(total_rewards),
            "std_reward": np.std(total_rewards),
            "mean_length": np.mean(episode_lengths),
            "success_rate": success_rate / n_episodes,
            "median_reward": np.median(total_rewards),
            "min_reward": np.min(total_rewards),
            "max_reward": np.max(total_rewards)
        }

        return metrics

    def train_with_recovered_reward(self,
                                    reward_grid: np.ndarray,
                                    algorithm: str = "value_iteration") -> Dict[Tuple[int, int], Dict[Action, float]]:
        """
        Train policy using recovered reward.

        Args:
            reward_grid: Recovered reward function
            algorithm: RL algorithm ("value_iteration", "q_learning", "policy_iteration")

        Returns:
            Trained policy
        """
        print(f"Training policy using {algorithm} with recovered reward...")

        if algorithm == "value_iteration":
            policy = self.value_iteration(reward_grid)
        elif algorithm == "q_learning":
            policy = self.q_learning(reward_grid)
        elif algorithm == "policy_iteration":
            policy = self.policy_iteration(reward_grid)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}. Use 'value_iteration', 'q_learning', or 'policy_iteration'.")

        return policy


def test_rl_training():
    """Test RL policy training."""
    from environment.gridworld_env import create_default_gridworld
    from data.trajectory_generator import TrajectoryGenerator

    print("Testing RL Policy Training")
    print("=" * 50)

    # Create environment
    env = create_default_gridworld()
    print(f"Environment: {env.grid_size} grid")

    # Create a simple reward function (goal at bottom-right)
    reward_grid = np.zeros(env.grid_size)
    reward_grid[4, 4] = 1.0

    print(f"\nTrue reward: goal at (4,4) with reward {reward_grid[4, 4]}")

    # Initialize RL trainer
    trainer = RLPolicyTrainer(
        env=env,
        discount=0.9,
        learning_rate=0.1,
        epsilon=0.1,
        n_episodes=500
    )

    # Test value iteration
    print("\n1. Value Iteration:")
    vi_policy = trainer.value_iteration(reward_grid)

    # Evaluate
    vi_metrics = trainer.evaluate_policy(vi_policy, reward_grid, n_episodes=100)
    print(f"   Mean reward: {vi_metrics['mean_reward']:.3f}")
    print(f"   Success rate: {vi_metrics['success_rate']:.3f}")

    # Test policy iteration
    print("\n2. Policy Iteration:")
    pi_policy = trainer.policy_iteration(reward_grid)

    pi_metrics = trainer.evaluate_policy(pi_policy, reward_grid, n_episodes=100)
    print(f"   Mean reward: {pi_metrics['mean_reward']:.3f}")
    print(f"   Success rate: {pi_metrics['success_rate']:.3f}")

    # Test Q-learning
    print("\n3. Q-learning:")
    # Create new trainer for Q-learning (different parameters)
    q_trainer = RLPolicyTrainer(
        env=env,
        discount=0.9,
        learning_rate=0.2,
        epsilon=0.3,
        n_episodes=1000
    )

    q_policy = q_trainer.q_learning(reward_grid)

    q_metrics = q_trainer.evaluate_policy(q_policy, reward_grid, n_episodes=100)
    print(f"   Mean reward: {q_metrics['mean_reward']:.3f}")
    print(f"   Success rate: {q_metrics['success_rate']:.3f}")

    # Compare policies at start state
    start_state = (0, 0)
    print(f"\nPolicy at start state {start_state}:")
    if start_state in vi_policy:
        print("  Value iteration:")
        for action, prob in vi_policy[start_state].items():
            if prob > 0:
                print(f"    {action.name}: {prob:.3f}")

    if start_state in pi_policy:
        print("  Policy iteration:")
        for action, prob in pi_policy[start_state].items():
            if prob > 0:
                print(f"    {action.name}: {prob:.3f}")

    if start_state in q_policy:
        print("  Q-learning:")
        for action, prob in q_policy[start_state].items():
            if prob > 0.1:
                print(f"    {action.name}: {prob:.3f}")

    # Test with a different reward function
    print("\n" + "=" * 50)
    print("Testing with alternative reward function...")

    # Reward function with penalty near obstacles
    alt_reward = np.full(env.grid_size, -0.01)
    alt_reward[4, 4] = 1.0
    # Add penalty near obstacles
    for obstacle in env.obstacles:
        r, c = obstacle
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < env.grid_size[0] and 0 <= nc < env.grid_size[1]:
                    alt_reward[nr, nc] = -0.1

    print("Training with obstacle-avoiding reward...")
    alt_trainer = RLPolicyTrainer(env, discount=0.9)
    alt_policy = alt_trainer.value_iteration(alt_reward)

    alt_metrics = alt_trainer.evaluate_policy(alt_policy, alt_reward, n_episodes=100)
    print(f"Mean reward: {alt_metrics['mean_reward']:.3f}")
    print(f"Success rate: {alt_metrics['success_rate']:.3f}")


if __name__ == "__main__":
    test_rl_training()