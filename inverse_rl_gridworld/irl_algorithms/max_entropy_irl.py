"""
Maximum Entropy Inverse Reinforcement Learning (MaxEnt IRL)
Implementation based on Ziebart et al. (2008) algorithm.

The algorithm finds a reward function that maximizes the likelihood of
expert demonstrations under the maximum entropy principle.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict
import warnings

from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import Trajectory, compute_feature_expectations


class MaxEntIRL:
    """
    Maximum Entropy Inverse Reinforcement Learning.

    Attributes:
        env (GridWorldEnv): Grid world environment
        discount (float): Discount factor
        learning_rate (float): Learning rate for gradient descent
        n_iterations (int): Number of gradient descent iterations
        regularization (float): L2 regularization strength
        temperature (float): Temperature parameter for softmax
        reward_weights (np.ndarray): Learned reward weights
    """

    def __init__(self,
                 env: GridWorldEnv,
                 discount: float = 0.9,
                 learning_rate: float = 0.1,
                 n_iterations: int = 100,
                 regularization: float = 0.01,
                 temperature: float = 1.0):
        """
        Initialize MaxEnt IRL.

        Args:
            env: Grid world environment
            discount: Discount factor
            learning_rate: Learning rate for gradient descent
            n_iterations: Number of gradient descent iterations
            regularization: L2 regularization strength
            temperature: Temperature parameter
        """
        self.env = env
        self.discount = discount
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.temperature = temperature

        # Get all states (excluding obstacles)
        self.states = self.env.get_all_states()
        self.n_states = len(self.states)

        # Map states to indices
        self.state_to_idx = {state: i for i, state in enumerate(self.states)}
        self.idx_to_state = {i: state for state, i in self.state_to_idx.items()}

        # Precompute transition probabilities
        self._precompute_transitions()

        # Initialize reward weights (one per state feature)
        self.reward_weights = np.zeros(self.n_states)
        self.feature_matrix = np.eye(self.n_states)  # One-hot features

        # Cache for computed values
        self._soft_value_cache = {}
        self._state_visitation_cache = {}

    def _precompute_transitions(self) -> None:
        """Precompute transition probability matrices."""
        n_states = self.n_states
        n_actions = len(Action)

        # P[s, a, s'] = probability of transition from state s to s' given action a
        self.P = np.zeros((n_states, n_actions, n_states))

        for i, s in enumerate(self.states):
            for a_idx, action in enumerate(Action):
                for j, s_prime in enumerate(self.states):
                    prob = self.env.get_transition_probability(s, action, s_prime)
                    self.P[i, a_idx, j] = prob

    def _reward(self, state_idx: int) -> float:
        """
        Compute reward for a state given current weights.

        Args:
            state_idx: State index

        Returns:
            Reward value
        """
        return np.dot(self.reward_weights, self.feature_matrix[state_idx])

    def _soft_value_iteration(self, reward_weights: np.ndarray) -> np.ndarray:
        """
        Compute soft value function (log partition function) using soft value iteration.

        Args:
            reward_weights: Current reward weights

        Returns:
            Soft value function V_soft[s]
        """
        n_states = self.n_states
        n_actions = len(Action)

        # Initialize soft values
        V = np.zeros(n_states)

        # Soft value iteration
        for _ in range(100):
            V_old = V.copy()

            for i in range(n_states):
                # Compute Q-values for all actions
                q_values = np.zeros(n_actions)
                for a in range(n_actions):
                    # Expected next value
                    next_v = 0
                    for j in range(n_states):
                        if self.P[i, a, j] > 0:
                            next_v += self.P[i, a, j] * V_old[j]

                    # Q(s, a) = R(s) + discount * next_v
                    q_values[a] = self._reward(i) + self.discount * next_v

                # Softmax over actions: V(s) = log(sum_a exp(Q(s, a)/temperature))
                # Using log-sum-exp for numerical stability
                max_q = np.max(q_values / self.temperature)
                exp_q = np.exp((q_values / self.temperature) - max_q)
                V[i] = max_q + np.log(np.sum(exp_q))

            # Check convergence
            if np.max(np.abs(V - V_old)) < 1e-6:
                break

        # Cache result
        key = tuple(reward_weights)
        self._soft_value_cache[key] = V.copy()

        return V

    def _compute_state_visitation_frequencies(self,
                                              reward_weights: np.ndarray,
                                              initial_state_probs: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute expected state visitation frequencies.

        Args:
            reward_weights: Current reward weights
            initial_state_probs: Initial state distribution (uniform if None)

        Returns:
            State visitation frequencies
        """
        n_states = self.n_states
        n_actions = len(Action)

        if initial_state_probs is None:
            initial_state_probs = np.ones(n_states) / n_states

        # Compute soft value function
        V = self._soft_value_iteration(reward_weights)

        # Compute state-action visitation frequencies using backward pass
        # Initialize state visitation
        D = np.zeros(n_states)

        # Backward pass to compute state occupancies
        # We'll use a simplified approach: compute probability of reaching each state
        # This is an approximation; full algorithm would use forward-backward

        # Alternative: compute via expected feature counts from many sampled trajectories
        # For simplicity, we'll sample trajectories
        n_samples = 1000
        max_steps = 50

        visitation_counts = np.zeros(n_states)

        for _ in range(n_samples):
            # Sample initial state
            state_idx = np.random.choice(n_states, p=initial_state_probs)
            state = self.idx_to_state[state_idx]

            # Reset environment to this state
            self.env.current_state = state

            steps = 0
            while steps < max_steps:
                # Get current state index
                state_idx = self.state_to_idx[self.env.current_state]

                # Compute action probabilities using soft Q-values
                q_values = np.zeros(n_actions)
                for a in range(n_actions):
                    # Compute expected next value
                    next_v = 0
                    for j in range(n_states):
                        if self.P[state_idx, a, j] > 0:
                            next_v += self.P[state_idx, a, j] * V[j]

                    q_values[a] = self._reward(state_idx) + self.discount * next_v

                # Softmax policy
                exp_q = np.exp((q_values / self.temperature) - np.max(q_values / self.temperature))
                action_probs = exp_q / np.sum(exp_q)

                # Sample action
                action_idx = np.random.choice(n_actions, p=action_probs)
                action = list(Action)[action_idx]

                # Take step
                next_state, _, done, _ = self.env.step(action)

                # Count visitation
                visitation_counts[state_idx] += 1

                if done:
                    break

                steps += 1

        # Normalize
        if visitation_counts.sum() > 0:
            D = visitation_counts / visitation_counts.sum()

        # Cache result
        key = (tuple(reward_weights), tuple(initial_state_probs) if initial_state_probs is not None else None)
        self._state_visitation_cache[key] = D.copy()

        return D

    def _compute_expected_features(self,
                                   reward_weights: np.ndarray,
                                   initial_state_probs: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute expected feature counts under current reward.

        Args:
            reward_weights: Current reward weights
            initial_state_probs: Initial state distribution

        Returns:
            Expected feature counts
        """
        # Compute state visitation frequencies
        D = self._compute_state_visitation_frequencies(reward_weights, initial_state_probs)

        # Expected features: sum_s D[s] * phi(s)
        expected_features = D @ self.feature_matrix

        return expected_features

    def fit(self, trajectories: List[Trajectory]) -> np.ndarray:
        """
        Learn reward function from expert trajectories using gradient descent.

        Args:
            trajectories: List of expert trajectories

        Returns:
            Learned reward weights
        """
        # Compute expert feature counts
        expert_features = compute_feature_expectations(trajectories, self.discount)

        # Estimate initial state distribution from trajectories
        initial_state_probs = np.zeros(self.n_states)
        for traj in trajectories:
            if traj.states:
                first_state = traj.states[0]
                if first_state in self.state_to_idx:
                    idx = self.state_to_idx[first_state]
                    initial_state_probs[idx] += 1
        if initial_state_probs.sum() > 0:
            initial_state_probs /= initial_state_probs.sum()
        else:
            initial_state_probs = np.ones(self.n_states) / self.n_states

        # Gradient descent
        for iteration in range(self.n_iterations):
            # Compute expected features under current reward
            expected_features = self._compute_expected_features(
                self.reward_weights, initial_state_probs
            )

            # Compute gradient: expert_features - expected_features - regularization * weights
            gradient = expert_features - expected_features - self.regularization * self.reward_weights

            # Update weights
            self.reward_weights += self.learning_rate * gradient

            # Optional: clip weights
            self.reward_weights = np.clip(self.reward_weights, -10, 10)

            # Print progress
            if iteration % 10 == 0:
                loss = np.linalg.norm(expert_features - expected_features) + \
                       self.regularization * np.linalg.norm(self.reward_weights)
                print(f"Iteration {iteration}: loss = {loss:.4f}")

        return self.reward_weights

    def learn_reward_from_trajectories(self,
                                       trajectories: List[Trajectory],
                                       return_policy: bool = False) -> np.ndarray:
        """
        Learn reward function from trajectories (convenience method).

        Args:
            trajectories: List of expert trajectories
            return_policy: If True, also return optimal policy

        Returns:
            Learned reward vector, and optionally optimal policy
        """
        # Learn reward weights
        weights = self.fit(trajectories)

        # Convert weights to grid reward
        reward_grid = np.zeros(self.env.grid_size)
        for state, idx in self.state_to_idx.items():
            reward_grid[state] = weights[idx]

        if return_policy:
            # Compute optimal policy for learned reward
            policy = self._compute_optimal_policy(weights)
            return reward_grid, policy
        else:
            return reward_grid

    def _compute_optimal_policy(self, reward_weights: np.ndarray) -> Dict[Tuple[int, int], Dict[Action, float]]:
        """
        Compute optimal policy for given reward weights.

        Args:
            reward_weights: Reward weights

        Returns:
            Policy mapping states to action probabilities
        """
        n_states = self.n_states
        n_actions = len(Action)

        # Compute soft value function
        V = self._soft_value_iteration(reward_weights)

        # Compute policy for each state
        policy = {}
        for i, state in enumerate(self.states):
            # Compute Q-values
            q_values = np.zeros(n_actions)
            for a in range(n_actions):
                # Expected next value
                next_v = 0
                for j in range(n_states):
                    if self.P[i, a, j] > 0:
                        next_v += self.P[i, a, j] * V[j]

                q_values[a] = self._reward(i) + self.discount * next_v

            # Softmax policy
            exp_q = np.exp((q_values / self.temperature) - np.max(q_values / self.temperature))
            action_probs = exp_q / np.sum(exp_q)

            # Map to action enum
            action_dict = {}
            for a_idx, action in enumerate(Action):
                action_dict[action] = action_probs[a_idx]

            policy[state] = action_dict

        return policy

    def compute_trajectory_probability(self,
                                       trajectory: Trajectory,
                                       reward_weights: np.ndarray) -> float:
        """
        Compute probability of a trajectory under current reward.

        Args:
            trajectory: Trajectory
            reward_weights: Reward weights

        Returns:
            Probability of trajectory
        """
        # Compute soft value function
        V = self._soft_value_iteration(reward_weights)

        # Compute probability using soft Q-values
        log_prob = 0.0
        discount = 1.0

        for t in range(len(trajectory.states)):
            state = trajectory.states[t]
            action = trajectory.actions[t]

            if action is None:  # Final state
                continue

            state_idx = self.state_to_idx[state]
            action_idx = action.value

            # Compute Q-values for all actions at this state
            q_values = np.zeros(len(Action))
            for a in range(len(Action)):
                # Expected next value
                next_v = 0
                for j in range(self.n_states):
                    if self.P[state_idx, a, j] > 0:
                        next_v += self.P[state_idx, a, j] * V[j]

                q_values[a] = self._reward(state_idx) + self.discount * next_v

            # Compute probability of taken action
            exp_q = np.exp((q_values / self.temperature) - np.max(q_values / self.temperature))
            action_probs = exp_q / np.sum(exp_q)

            log_prob += np.log(action_probs[action_idx] + 1e-10) * discount
            discount *= self.discount

        return np.exp(log_prob)


def test_maxent_irl():
    """Test MaxEnt IRL algorithm."""
    from environment.gridworld_env import create_default_gridworld
    from data.trajectory_generator import TrajectoryGenerator

    print("Testing Maximum Entropy IRL")
    print("=" * 50)

    # Create environment
    env = create_default_gridworld()
    print(f"Environment: {env.grid_size} grid")
    print(f"Number of states: {len(env.get_all_states())}")

    # Generate expert trajectories
    generator = TrajectoryGenerator(env, max_steps=50)

    # Create expert reward (goal at bottom-right)
    expert_reward = np.zeros(env.grid_size)
    expert_reward[4, 4] = 1.0

    expert_trajs = generator.generate_expert_trajectories(
        n_trajectories=20,  # More trajectories for MaxEnt
        expert_reward=expert_reward,
        temperature=0.5,
        discount=0.9
    )

    print(f"\nGenerated {len(expert_trajs)} expert trajectories")

    # Initialize MaxEnt IRL
    irl = MaxEntIRL(
        env,
        discount=0.9,
        learning_rate=0.1,
        n_iterations=50,
        regularization=0.01,
        temperature=1.0
    )

    # Learn reward
    try:
        learned_reward, learned_policy = irl.learn_reward_from_trajectories(
            expert_trajs, return_policy=True
        )

        print("\nLearned reward summary:")
        print(f"Min: {learned_reward.min():.3f}, Max: {learned_reward.max():.3f}")
        print(f"Mean absolute error from true reward: {np.mean(np.abs(learned_reward - expert_reward)):.3f}")

        # Compare with true reward at goal
        print(f"\nGoal state (4,4):")
        print(f"True reward: {expert_reward[4, 4]:.3f}")
        print(f"Learned reward: {learned_reward[4, 4]:.3f}")

        # Check if learned policy is reasonable
        if (0, 0) in learned_policy:
            print(f"\nLearned policy at start state (0,0):")
            start_policy = learned_policy[(0, 0)]
            for action, prob in start_policy.items():
                if prob > 0.1:
                    print(f"  {action.name}: {prob:.3f}")

        # Compute probability of expert trajectories under learned reward
        print("\nTrajectory probabilities under learned reward:")
        for i, traj in enumerate(expert_trajs[:3]):
            prob = irl.compute_trajectory_probability(traj, irl.reward_weights)
            print(f"Trajectory {i+1}: probability = {prob:.6f}")

    except Exception as e:
        print(f"\nMaxEnt IRL failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_maxent_irl()