"""
Maximum Margin Inverse Reinforcement Learning (MMIRL)
Implementation based on Abbeel & Ng (2004) algorithm.

The algorithm finds a reward function that maximizes the margin between
the expert policy and all other policies.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import warnings

try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except ImportError:
    CVXPY_AVAILABLE = False
    warnings.warn("cvxpy is not available. MMIRL will use quadratic programming fallback.")


from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import Trajectory, compute_feature_expectations


class MaxMarginIRL:
    """
    Maximum Margin Inverse Reinforcement Learning.

    Attributes:
        env (GridWorldEnv): Grid world environment
        discount (float): Discount factor
        R_max (float): Maximum reward value constraint
        epsilon (float): Convergence threshold for feature matching
        n_iterations (int): Maximum number of iterations
    """

    def __init__(self,
                 env: GridWorldEnv,
                 discount: float = 0.9,
                 R_max: float = 1.0,
                 epsilon: float = 0.01,
                 n_iterations: int = 20):
        """
        Initialize MMIRL.

        Args:
            env: Grid world environment
            discount: Discount factor
            R_max: Maximum absolute value of reward
            epsilon: Convergence threshold
            n_iterations: Maximum number of iterations
        """
        self.env = env
        self.discount = discount
        self.R_max = R_max
        self.epsilon = epsilon
        self.n_iterations = n_iterations

        # Get all states (excluding obstacles)
        self.states = self.env.get_all_states()
        self.n_states = len(self.states)

        # Map states to indices
        self.state_to_idx = {state: i for i, state in enumerate(self.states)}

        # Precompute transition probabilities
        self._precompute_transitions()

        # Store learned reward and policies
        self.reward_weights = None
        self.policies = []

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

    def _compute_feature_expectations(self, trajectories: List[Trajectory]) -> np.ndarray:
        """
        Compute feature expectations from expert trajectories.

        Args:
            trajectories: List of expert trajectories

        Returns:
            Feature expectations vector
        """
        return compute_feature_expectations(trajectories, self.discount)

    def _compute_policy_feature_expectations(self, policy: np.ndarray) -> np.ndarray:
        """
        Compute feature expectations for a given policy.

        Args:
            policy: Policy matrix [n_states, n_actions]

        Returns:
            Feature expectations vector
        """
        n_states = self.n_states
        n_actions = len(Action)

        # Compute state visitation frequencies under policy
        # Solve: mu = (1 - discount) * p0 + discount * P_pi^T * mu
        # where mu is stationary distribution, p0 is initial state distribution

        # Uniform initial state distribution
        p0 = np.ones(n_states) / n_states

        # Compute P_pi: transition matrix under policy
        P_pi = np.zeros((n_states, n_states))
        for i in range(n_states):
            for a in range(n_actions):
                P_pi[i] += policy[i, a] * self.P[i, a]

        # Solve linear system: mu = (1 - discount) * p0 + discount * P_pi^T * mu
        # Rearrange: (I - discount * P_pi^T) * mu = (1 - discount) * p0
        A = np.eye(n_states) - self.discount * P_pi.T
        b = (1 - self.discount) * p0
        mu = np.linalg.solve(A, b)

        # Compute feature expectations: sum_s mu[s] * phi(s)
        # phi(s) is one-hot encoding of state
        phi = np.eye(n_states)  # One-hot features
        feature_expectations = mu @ phi

        return feature_expectations

    def _compute_optimal_policy(self, reward: np.ndarray) -> np.ndarray:
        """
        Compute optimal policy for given reward using value iteration.

        Args:
            reward: Reward vector (one per state)

        Returns:
            Policy matrix [n_states, n_actions]
        """
        n_states = self.n_states
        n_actions = len(Action)

        # Value iteration
        V = np.zeros(n_states)
        for _ in range(100):
            delta = 0
            for i in range(n_states):
                # Compute Q-values
                q_values = np.zeros(n_actions)
                for a in range(n_actions):
                    q_values[a] = reward[i] + self.discount * np.dot(self.P[i, a], V)

                new_v = np.max(q_values)
                delta = max(delta, abs(new_v - V[i]))
                V[i] = new_v

            if delta < 1e-6:
                break

        # Extract deterministic policy
        policy = np.zeros((n_states, n_actions))
        for i in range(n_states):
            # Compute Q-values one more time
            q_values = np.zeros(n_actions)
            for a in range(n_actions):
                q_values[a] = reward[i] + self.discount * np.dot(self.P[i, a], V)

            # Deterministic policy
            policy[i, np.argmax(q_values)] = 1.0

        return policy

    def fit(self, trajectories: List[Trajectory]) -> np.ndarray:
        """
        Learn reward function from expert trajectories.

        Args:
            trajectories: List of expert trajectories

        Returns:
            Learned reward vector (one per state)
        """
        # Compute expert feature expectations
        expert_feature_exp = self._compute_feature_expectations(trajectories)
        n_features = expert_feature_exp.shape[0]

        # Initialize variables
        if self.reward_weights is None:
            self.reward_weights = np.zeros(n_features)  # Reward = w^T * phi(s)
        self.policies = []

        # Initialize policy set with random policy
        random_policy = np.ones((self.n_states, len(Action))) / len(Action)
        self.policies.append(random_policy)

        # Main algorithm
        for iteration in range(self.n_iterations):
            print(f"Iteration {iteration + 1}/{self.n_iterations}")

            # Solve for reward weights that maximize margin
            try:
                new_weights = self._solve_qp(expert_feature_exp, self.policies)
            except Exception as e:
                warnings.warn(f"QP failed: {e}. Using subgradient method.")
                new_weights = self._solve_subgradient(expert_feature_exp, self.policies)

            self.reward_weights = new_weights

            # Compute reward from weights
            reward = self.reward_weights  # Since phi(s) is one-hot, reward[i] = w[i]

            # Compute optimal policy for current reward
            new_policy = self._compute_optimal_policy(reward)

            # Check if new policy is already in set
            policy_exists = False
            for policy in self.policies:
                if np.allclose(policy, new_policy):
                    policy_exists = True
                    break

            if policy_exists:
                print("Policy already in set. Convergence reached.")
                break

            # Add new policy to set
            self.policies.append(new_policy)

            # Compute feature expectations of new policy
            policy_feature_exp = self._compute_policy_feature_expectations(new_policy)

            # Check convergence: expert within epsilon of convex hull
            if self._check_convergence(expert_feature_exp, self.policies):
                print(f"Converged after {iteration + 1} iterations.")
                break

        return self.reward_weights

    def _solve_qp(self, expert_feature_exp: np.ndarray, policies: List[np.ndarray]) -> np.ndarray:
        """
        Solve quadratic program to find reward weights.

        Args:
            expert_feature_exp: Expert feature expectations
            policies: List of policies

        Returns:
            Reward weights
        """
        if not CVXPY_AVAILABLE:
            raise ImportError("cvxpy is required for QP solution.")

        n_features = expert_feature_exp.shape[0]
        n_policies = len(policies)

        # Decision variable: reward weights
        w = cp.Variable(n_features)

        # Constraints: reward weights bounded
        constraints = [cp.norm(w, 'inf') <= self.R_max]

        # Constraints: margin constraints
        for i, policy in enumerate(policies):
            policy_feature_exp = self._compute_policy_feature_expectations(policy)
            margin = cp.sum(cp.multiply(w, expert_feature_exp - policy_feature_exp))
            constraints.append(margin >= 1.0)  # Margin of at least 1

        # Objective: minimize norm of weights (for simplicity)
        objective = cp.Minimize(cp.norm(w, 2))

        # Solve
        problem = cp.Problem(objective, constraints)
        problem.solve()

        if w.value is None:
            raise RuntimeError("QP solution failed.")

        return w.value

    def _solve_subgradient(self,
                           expert_feature_exp: np.ndarray,
                           policies: List[np.ndarray]) -> np.ndarray:
        """
        Solve using subgradient descent (fallback when QP fails).

        Args:
            expert_feature_exp: Expert feature expectations
            policies: List of policies

        Returns:
            Reward weights
        """
        n_features = expert_feature_exp.shape[0]
        w = np.zeros(n_features)

        learning_rate = 0.1
        n_iter = 100

        for _ in range(n_iter):
            # Compute subgradient
            grad = np.zeros(n_features)

            # Find policy with smallest margin
            min_margin = float('inf')
            worst_policy_exp = None

            for policy in policies:
                policy_exp = self._compute_policy_feature_expectations(policy)
                margin = np.dot(w, expert_feature_exp - policy_exp)

                if margin < min_margin:
                    min_margin = margin
                    worst_policy_exp = policy_exp

            if worst_policy_exp is not None and min_margin < 1.0:
                # Subgradient: expert_feature_exp - worst_policy_exp
                grad = expert_feature_exp - worst_policy_exp
            else:
                # All margins satisfied, minimize norm
                grad = w

            # Update
            w = w - learning_rate * grad

            # Project to feasible set
            w_norm = np.linalg.norm(w, np.inf)
            if w_norm > self.R_max:
                w = w * self.R_max / w_norm

            # Decay learning rate
            learning_rate *= 0.99

        return w

    def _check_convergence(self,
                           expert_feature_exp: np.ndarray,
                           policies: List[np.ndarray]) -> bool:
        """
        Check if expert feature expectations are within epsilon of convex hull.

        Args:
            expert_feature_exp: Expert feature expectations
            policies: List of policies

        Returns:
            True if converged
        """
        # This is a simplified check
        # In full algorithm, would solve for closest point in convex hull
        n_policies = len(policies)

        # Compute feature expectations for all policies
        policy_exps = []
        for policy in policies:
            exp = self._compute_policy_feature_expectations(policy)
            policy_exps.append(exp)

        policy_exps = np.array(policy_exps)

        # Simple check: is expert close to mean of policy expectations?
        mean_policy_exp = np.mean(policy_exps, axis=0)
        distance = np.linalg.norm(expert_feature_exp - mean_policy_exp)

        return distance < self.epsilon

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
            reward_vector = weights  # One-hot features
            policy_matrix = self._compute_optimal_policy(reward_vector)

            # Convert to grid format
            policy_grid = {}
            for state, idx in self.state_to_idx.items():
                policy_grid[state] = {action: policy_matrix[idx, action.value] for action in Action}

            return reward_grid, policy_grid
        else:
            return reward_grid


def test_max_margin_irl():
    """Test Max Margin IRL algorithm."""
    from environment.gridworld_env import create_default_gridworld
    from data.trajectory_generator import TrajectoryGenerator

    print("Testing Maximum Margin IRL")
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
        n_trajectories=10,
        expert_reward=expert_reward,
        temperature=0.3,
        discount=0.9
    )

    print(f"\nGenerated {len(expert_trajs)} expert trajectories")

    # Initialize MMIRL
    irl = MaxMarginIRL(env, discount=0.9, R_max=1.0, epsilon=0.01, n_iterations=10)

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

    except ImportError as e:
        print(f"\nSkipping MMIRL test (cvxpy required for QP): {e}")
    except Exception as e:
        print(f"\nMMIRL failed: {e}")


if __name__ == "__main__":
    test_max_margin_irl()