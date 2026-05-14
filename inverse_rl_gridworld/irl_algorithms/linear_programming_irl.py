"""
Linear Programming Inverse Reinforcement Learning (LPIRL)
Implementation of the algorithm from Ng & Russell (2000).

The algorithm formulates IRL as a linear programming problem to find a reward function
that makes the expert policy optimal.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import warnings

try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except ImportError:
    try:
        import pulp
        CVXPY_AVAILABLE = False
        PULP_AVAILABLE = True
    except ImportError:
        CVXPY_AVAILABLE = False
        PULP_AVAILABLE = False
        warnings.warn("Neither cvxpy nor pulp is available. LPIRL will not work.")


from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import Trajectory, compute_feature_expectations


class LinearProgrammingIRL:
    """
    Linear Programming Inverse Reinforcement Learning.

    Attributes:
        env (GridWorldEnv): Grid world environment
        discount (float): Discount factor
        R_max (float): Maximum reward value constraint
        eps (float): Small constant for optimality margin
        solver (str): LP solver to use
    """

    def __init__(self,
                 env: GridWorldEnv,
                 discount: float = 0.9,
                 R_max: float = 1.0,
                 eps: float = 0.01,
                 solver: str = "ECOS"):
        """
        Initialize LPIRL.

        Args:
            env: Grid world environment
            discount: Discount factor
            R_max: Maximum absolute value of reward
            eps: Optimality margin
            solver: LP solver (for cvxpy)
        """
        self.env = env
        self.discount = discount
        self.R_max = R_max
        self.eps = eps
        self.solver = solver

        # Get all states (excluding obstacles)
        self.states = self.env.get_all_states()
        self.n_states = len(self.states)

        # Map states to indices
        self.state_to_idx = {state: i for i, state in enumerate(self.states)}

        # Precompute transition probabilities
        self._precompute_transitions()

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

    def _compute_value_function(self, reward: np.ndarray) -> np.ndarray:
        """
        Compute optimal value function for given reward using value iteration.

        Args:
            reward: Reward vector (one per state)

        Returns:
            Value function vector
        """
        n_states = self.n_states
        n_actions = len(Action)

        V = np.zeros(n_states)

        # Value iteration
        for _ in range(100):
            delta = 0
            for i in range(n_states):
                # Compute Q-values for all actions
                q_values = np.zeros(n_actions)
                for a in range(n_actions):
                    # Q(s, a) = R(s) + discount * sum_{s'} P(s'|s,a) * V(s')
                    q_values[a] = reward[i] + self.discount * np.dot(self.P[i, a], V)

                new_v = np.max(q_values)
                delta = max(delta, abs(new_v - V[i]))
                V[i] = new_v

            if delta < 1e-6:
                break

        return V

    def _compute_optimal_policy(self, reward: np.ndarray) -> np.ndarray:
        """
        Compute optimal policy for given reward.

        Args:
            reward: Reward vector (one per state)

        Returns:
            Policy matrix [n_states, n_actions] where each row sums to 1
        """
        n_states = self.n_states
        n_actions = len(Action)

        # First compute value function
        V = self._compute_value_function(reward)

        # Compute Q-values
        Q = np.zeros((n_states, n_actions))
        for i in range(n_states):
            for a in range(n_actions):
                Q[i, a] = reward[i] + self.discount * np.dot(self.P[i, a], V)

        # Deterministic optimal policy
        policy = np.zeros((n_states, n_actions))
        policy[np.arange(n_states), np.argmax(Q, axis=1)] = 1.0

        return policy

    def _expert_policy_from_trajectories(self, trajectories: List[Trajectory]) -> np.ndarray:
        """
        Estimate expert policy from trajectories.

        Args:
            trajectories: List of expert trajectories

        Returns:
            Estimated expert policy matrix [n_states, n_actions]
        """
        n_states = self.n_states
        n_actions = len(Action)

        # Count state-action visits
        counts = np.zeros((n_states, n_actions))

        for trajectory in trajectories:
            for state, action in trajectory.get_state_action_pairs():
                if action is not None:
                    i = self.state_to_idx[state]
                    a_idx = action.value
                    counts[i, a_idx] += 1

        # Convert to probabilities
        policy = np.zeros((n_states, n_actions))
        for i in range(n_states):
            total = counts[i].sum()
            if total > 0:
                policy[i] = counts[i] / total
            else:
                # No data for this state, use uniform
                policy[i] = 1.0 / n_actions

        return policy

    def fit(self, trajectories: List[Trajectory]) -> np.ndarray:
        """
        Learn reward function from expert trajectories.

        Args:
            trajectories: List of expert trajectories

        Returns:
            Learned reward vector (one per state)
        """
        if not CVXPY_AVAILABLE and not PULP_AVAILABLE:
            raise ImportError("Neither cvxpy nor pulp is installed. Please install one of them.")

        n_states = self.n_states
        n_actions = len(Action)

        # Get expert policy
        expert_policy = self._expert_policy_from_trajectories(trajectories)

        if CVXPY_AVAILABLE:
            return self._fit_cvxpy(expert_policy, n_states, n_actions)
        else:
            return self._fit_pulp(expert_policy, n_states, n_actions)

    def _fit_cvxpy(self, expert_policy: np.ndarray, n_states: int, n_actions: int) -> np.ndarray:
        """
        Solve LP using cvxpy.

        Args:
            expert_policy: Expert policy matrix
            n_states: Number of states
            n_actions: Number of actions

        Returns:
            Learned reward vector
        """
        # Decision variables
        R = cp.Variable(n_states)  # Reward vector
        V = cp.Variable(n_states)  # Value function

        # Constraints
        constraints = []

        # Reward bounds
        constraints.append(R >= -self.R_max)
        constraints.append(R <= self.R_max)

        # Bellman constraints for expert policy optimality
        for i in range(n_states):
            for a in range(n_actions):
                # For each state i and action a:
                # V[i] >= R[i] + discount * sum_{j} P[i, a, j] * V[j]
                # with strict inequality for non-optimal actions
                if expert_policy[i, a] < 0.5:  # Not expert's action
                    constraints.append(
                        V[i] >= R[i] + self.discount * cp.sum(cp.multiply(self.P[i, a], V)) + self.eps
                    )
                else:  # Expert's action
                    constraints.append(
                        V[i] >= R[i] + self.discount * cp.sum(cp.multiply(self.P[i, a], V))
                    )

        # Additional constraint to avoid trivial solution (all rewards zero)
        constraints.append(cp.sum(R) >= 0.1)

        # Objective: minimize sum of rewards (to get simplest reward function)
        objective = cp.Minimize(cp.sum(cp.abs(R)))

        # Solve problem
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=self.solver)
        except Exception as e:
            warnings.warn(f"CVXPY solver failed: {e}. Trying default solver.")
            problem.solve()

        if R.value is None:
            raise RuntimeError("LP solution failed. No reward vector found.")

        return R.value

    def _fit_pulp(self, expert_policy: np.ndarray, n_states: int, n_actions: int) -> np.ndarray:
        """
        Solve LP using pulp.

        Args:
            expert_policy: Expert policy matrix
            n_states: Number of states
            n_actions: Number of actions

        Returns:
            Learned reward vector
        """
        import pulp

        # Create problem
        prob = pulp.LpProblem("LPIRL", pulp.LpMinimize)

        # Create variables
        R_vars = [pulp.LpVariable(f"R_{i}", lowBound=-self.R_max, upBound=self.R_max)
                  for i in range(n_states)]
        V_vars = [pulp.LpVariable(f"V_{i}") for i in range(n_states)]

        # Objective: minimize sum of absolute rewards
        abs_R_vars = [pulp.LpVariable(f"abs_R_{i}", lowBound=0) for i in range(n_states)]
        for i in range(n_states):
            prob += abs_R_vars[i] >= R_vars[i]
            prob += abs_R_vars[i] >= -R_vars[i]

        prob += pulp.lpSum(abs_R_vars)

        # Constraints
        for i in range(n_states):
            for a in range(n_actions):
                # Compute expected next value
                expected_next_v = pulp.lpSum(self.P[i, a, j] * V_vars[j] for j in range(n_states))

                if expert_policy[i, a] < 0.5:  # Not expert's action
                    prob += V_vars[i] >= R_vars[i] + self.discount * expected_next_v + self.eps
                else:  # Expert's action
                    prob += V_vars[i] >= R_vars[i] + self.discount * expected_next_v

        # Avoid trivial solution
        prob += pulp.lpSum(R_vars) >= 0.1

        # Solve
        prob.solve(pulp.PULP_CBC_CMD(msg=False))

        if pulp.LpStatus[prob.status] != "Optimal":
            raise RuntimeError(f"LP solution failed with status: {pulp.LpStatus[prob.status]}")

        # Extract solution
        R = np.array([pulp.value(R_vars[i]) for i in range(n_states)])

        return R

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
        # Learn reward
        R = self.fit(trajectories)

        # Reshape to grid
        reward_grid = np.zeros(self.env.grid_size)
        for state, idx in self.state_to_idx.items():
            reward_grid[state] = R[idx]

        if return_policy:
            # Compute optimal policy for learned reward
            policy = self._compute_optimal_policy(R)

            # Convert to grid format
            policy_grid = {}
            for state, idx in self.state_to_idx.items():
                policy_grid[state] = {action: policy[idx, action.value] for action in Action}

            return reward_grid, policy_grid
        else:
            return reward_grid


def test_lpirl():
    """Test LPIRL algorithm."""
    from environment.gridworld_env import create_default_gridworld
    from data.trajectory_generator import TrajectoryGenerator

    print("Testing Linear Programming IRL")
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

    # Initialize LPIRL
    irl = LinearProgrammingIRL(env, discount=0.9, R_max=1.0, eps=0.01)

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
        goal_state = (4, 4)
        if goal_state in learned_policy:
            print(f"\nLearned policy at start state (0,0):")
            start_policy = learned_policy[(0, 0)]
            for action, prob in start_policy.items():
                if prob > 0.1:
                    print(f"  {action.name}: {prob:.3f}")

    except ImportError as e:
        print(f"\nSkipping LPIRL test: {e}")
        print("Install cvxpy or pulp to run LPIRL.")
    except Exception as e:
        print(f"\nLPIRL failed: {e}")


if __name__ == "__main__":
    test_lpirl()