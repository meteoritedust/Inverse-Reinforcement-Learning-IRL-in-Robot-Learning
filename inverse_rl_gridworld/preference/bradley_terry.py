"""
Bradley-Terry Model for Preference-based Reinforcement Learning
Implements the Bradley-Terry model for learning reward functions from pairwise preferences.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
import warnings

from data.trajectory_generator import Trajectory, compute_feature_expectations


@dataclass
class PreferencePair:
    """
    A pairwise preference comparison.

    Attributes:
        trajectory_a (Trajectory): First trajectory
        trajectory_b (Trajectory): Second trajectory
        preferred (int): 0 if trajectory_a preferred, 1 if trajectory_b preferred
        weight (float): Weight of this comparison
    """
    trajectory_a: Trajectory
    trajectory_b: Trajectory
    preferred: int  # 0 for A, 1 for B
    weight: float = 1.0


class BradleyTerryModel:
    """
    Bradley-Terry model for learning reward functions from pairwise preferences.

    The model assumes the probability of preferring trajectory A over B is:
    P(A > B) = σ(R(A) - R(B)) = 1 / (1 + exp(-(R(A) - R(B))))

    where R(τ) = w^T * φ(τ) is the return of trajectory τ under reward weights w.

    Attributes:
        feature_dim (int): Dimension of feature vectors
        learning_rate (float): Learning rate for gradient ascent
        n_iterations (int): Number of training iterations
        regularization (float): L2 regularization strength
        reward_weights (np.ndarray): Learned reward weights
    """

    def __init__(self,
                 feature_dim: int,
                 learning_rate: float = 0.1,
                 n_iterations: int = 100,
                 regularization: float = 0.01):
        """
        Initialize Bradley-Terry model.

        Args:
            feature_dim: Dimension of feature vectors
            learning_rate: Learning rate for gradient ascent
            n_iterations: Number of training iterations
            regularization: L2 regularization strength
        """
        self.feature_dim = feature_dim
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization

        # Initialize reward weights
        self.reward_weights = np.zeros(feature_dim)

        # Store training history
        self.loss_history = []

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid function with numerical stability."""
        x = np.clip(x, -50, 50)  # Prevent overflow
        return 1.0 / (1.0 + np.exp(-x))

    def _log_sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Log sigmoid with numerical stability."""
        # Use log1p for numerical stability
        return -np.log1p(np.exp(-x))

    def _trajectory_return(self, trajectory: Trajectory) -> float:
        """
        Compute return of a trajectory under current reward weights.

        Uses length-normalized feature sums to keep returns bounded
        regardless of trajectory length, preventing sigmoid saturation.

        Args:
            trajectory: Trajectory

        Returns:
            Return (average reward per step)
        """
        features = np.zeros(self.feature_dim)
        for feat in trajectory.features:
            features += feat

        # Normalize by trajectory length to keep returns bounded
        n_steps = max(len(trajectory.features), 1)
        features /= n_steps

        return np.dot(self.reward_weights, features)

    def _feature_expectations(self, trajectory: Trajectory, discount: float = 1.0) -> np.ndarray:
        """
        Compute length-normalized feature expectations of a trajectory.

        Args:
            trajectory: Trajectory
            discount: Discount factor

        Returns:
            Feature expectations vector (normalized by trajectory length)
        """
        features = np.zeros(self.feature_dim)
        discount_factor = 1.0
        for feat in trajectory.features:
            features += discount_factor * feat
            discount_factor *= discount

        # Normalize by trajectory length for consistent scale
        n_steps = max(len(trajectory.features), 1)
        features /= n_steps

        return features

    def compute_preference_probability(self,
                                       trajectory_a: Trajectory,
                                       trajectory_b: Trajectory) -> float:
        """
        Compute probability of preferring trajectory A over B.

        Args:
            trajectory_a: First trajectory
            trajectory_b: Second trajectory

        Returns:
            P(A > B)
        """
        return_a = self._trajectory_return(trajectory_a)
        return_b = self._trajectory_return(trajectory_b)
        return self._sigmoid(return_a - return_b)

    def log_likelihood(self, preferences: List[PreferencePair]) -> float:
        """
        Compute log-likelihood of preferences under current model.

        Args:
            preferences: List of preference pairs

        Returns:
            Log-likelihood
        """
        log_lik = 0.0

        for pref in preferences:
            return_a = self._trajectory_return(pref.trajectory_a)
            return_b = self._trajectory_return(pref.trajectory_b)

            if pref.preferred == 0:  # A preferred
                prob = self._sigmoid(return_a - return_b)
                log_lik += pref.weight * np.log(prob + 1e-10)
            else:  # B preferred
                prob = self._sigmoid(return_b - return_a)
                log_lik += pref.weight * np.log(prob + 1e-10)

        # Add regularization
        log_lik -= self.regularization * np.sum(self.reward_weights ** 2)

        return log_lik

    def gradient(self, preferences: List[PreferencePair]) -> np.ndarray:
        """
        Compute gradient of log-likelihood with respect to reward weights.

        Args:
            preferences: List of preference pairs

        Returns:
            Gradient vector
        """
        grad = np.zeros(self.feature_dim)

        for pref in preferences:
            # Compute feature expectations
            feat_a = self._feature_expectations(pref.trajectory_a)
            feat_b = self._feature_expectations(pref.trajectory_b)

            # Compute probability of observed preference
            return_a = np.dot(self.reward_weights, feat_a)
            return_b = np.dot(self.reward_weights, feat_b)

            if pref.preferred == 0:  # A preferred
                # Gradient: (1 - P(A > B)) * (φ_a - φ_b)
                prob = self._sigmoid(return_a - return_b)
                grad += pref.weight * (1 - prob) * (feat_a - feat_b)
            else:  # B preferred
                # Gradient: (1 - P(B > A)) * (φ_b - φ_a)
                prob = self._sigmoid(return_b - return_a)
                grad += pref.weight * (1 - prob) * (feat_b - feat_a)

        # Add regularization gradient
        grad -= 2 * self.regularization * self.reward_weights

        return grad

    def fit(self, preferences: List[PreferencePair]) -> np.ndarray:
        """
        Learn reward weights from preference data using gradient ascent.

        Args:
            preferences: List of preference pairs

        Returns:
            Learned reward weights
        """
        if not preferences:
            warnings.warn("No preference data provided. Returning zero weights.")
            return self.reward_weights

        # Gradient ascent
        for iteration in range(self.n_iterations):
            # Compute gradient
            grad = self.gradient(preferences)

            # Update weights
            self.reward_weights += self.learning_rate * grad

            # Compute loss for monitoring
            loss = -self.log_likelihood(preferences)  # Negative log-likelihood
            self.loss_history.append(loss)

            # Print progress
            if iteration % 10 == 0:
                print(f"Iteration {iteration}: loss = {loss:.4f}, "
                      f"grad norm = {np.linalg.norm(grad):.4f}")

            # Early stopping if gradient is small
            if np.linalg.norm(grad) < 1e-4:
                print(f"Converged after {iteration} iterations.")
                break

        return self.reward_weights

    def predict_preference(self,
                           trajectory_a: Trajectory,
                           trajectory_b: Trajectory,
                           threshold: float = 0.5) -> Tuple[int, float]:
        """
        Predict preference between two trajectories.

        Args:
            trajectory_a: First trajectory
            trajectory_b: Second trajectory
            threshold: Decision threshold

        Returns:
            Tuple of (preferred_index, probability)
        """
        prob_a_preferred = self.compute_preference_probability(trajectory_a, trajectory_b)

        if prob_a_preferred > threshold:
            return 0, prob_a_preferred  # A preferred
        else:
            return 1, 1 - prob_a_preferred  # B preferred

    def accuracy(self, preferences: List[PreferencePair]) -> float:
        """
        Compute accuracy on preference data.

        Args:
            preferences: List of preference pairs

        Returns:
            Accuracy (0-1)
        """
        if not preferences:
            return 0.0

        correct = 0
        total = 0

        for pref in preferences:
            pred, _ = self.predict_preference(pref.trajectory_a, pref.trajectory_b)
            if pred == pref.preferred:
                correct += 1
            total += 1

        return correct / total if total > 0 else 0.0

    def generate_synthetic_preferences(self,
                                       trajectories: List[Trajectory],
                                       true_reward_weights: np.ndarray,
                                       n_comparisons: int = 100,
                                       noise: float = 0.1) -> List[PreferencePair]:
        """
        Generate synthetic preference data from true reward weights.

        Args:
            trajectories: List of trajectories
            true_reward_weights: True reward weights for generating preferences
            n_comparisons: Number of comparisons to generate
            noise: Probability of noisy (reversed) preferences

        Returns:
            List of preference pairs
        """
        preferences = []

        # Temporarily store true weights
        original_weights = self.reward_weights.copy()
        self.reward_weights = true_reward_weights

        for _ in range(n_comparisons):
            # Randomly select two trajectories
            idx_a, idx_b = np.random.choice(len(trajectories), size=2, replace=False)
            traj_a = trajectories[idx_a]
            traj_b = trajectories[idx_b]

            # Compute true preference probability
            true_prob = self.compute_preference_probability(traj_a, traj_b)

            # Determine preference (with noise)
            if np.random.random() < noise:
                # Noisy: reverse preference
                preferred = 1 if true_prob > 0.5 else 0
            else:
                # Correct preference
                preferred = 0 if true_prob > 0.5 else 1

            preferences.append(PreferencePair(
                trajectory_a=traj_a,
                trajectory_b=traj_b,
                preferred=preferred
            ))

        # Restore original weights
        self.reward_weights = original_weights

        return preferences

    def select_queries_actively(self,
                                trajectories: List[Trajectory],
                                n_queries: int = 10,
                                n_candidates: int = 100) -> List[Tuple[int, int]]:
        """
        Select the most informative trajectory pairs for preference querying using Active Learning.
        
        This method evaluates a pool of random candidate pairs and selects those
        where the model is most uncertain (i.e., preference probability is closest to 0.5).
        This maximizes the information gain from each query, reducing the total
        number of human annotations needed.

        Args:
            trajectories: List of available trajectories
            n_queries: Number of queries to select
            n_candidates: Number of random candidate pairs to evaluate

        Returns:
            List of (idx_a, idx_b) tuples representing the selected queries
        """
        if len(trajectories) < 2:
            warnings.warn("Not enough trajectories to form pairs.")
            return []

        candidate_pairs = []
        uncertainties = []

        # 1. Generate random candidate pairs
        for _ in range(n_candidates):
            idx_a, idx_b = np.random.choice(len(trajectories), size=2, replace=False)
            candidate_pairs.append((idx_a, idx_b))

            # 2. Compute probability P(A > B) using current model weights
            prob_a_preferred = self.compute_preference_probability(
                trajectories[idx_a], trajectories[idx_b]
            )

            # 3. Calculate uncertainty (distance from 0.5)
            # The closer to 0.5, the more uncertain the model is
            uncertainty = 1.0 - abs(prob_a_preferred - 0.5) * 2.0
            uncertainties.append(uncertainty)

        # 4. Select top-k pairs with highest uncertainty
        uncertainties = np.array(uncertainties)
        top_k_indices = np.argsort(uncertainties)[-n_queries:][::-1]  # Descending order

        selected_queries = [candidate_pairs[i] for i in top_k_indices]
        return selected_queries


def test_bradley_terry():
    """Test Bradley-Terry model."""
    from environment.gridworld_env import create_default_gridworld
    from data.trajectory_generator import TrajectoryGenerator

    print("Testing Bradley-Terry Model")
    print("=" * 50)

    # Create environment
    env = create_default_gridworld()
    print(f"Environment: {env.grid_size} grid")

    # Generate trajectories
    generator = TrajectoryGenerator(env, max_steps=30)
    trajectories = generator.generate_trajectories(50)

    print(f"Generated {len(trajectories)} trajectories")

    # Create feature dimension (one-hot state encoding)
    feature_dim = env.grid_size[0] * env.grid_size[1]

    # Create true reward weights (goal at bottom-right)
    true_weights = np.zeros(feature_dim)
    goal_idx = 4 * env.grid_size[1] + 4  # (4,4) position
    true_weights[goal_idx] = 1.0

    # Initialize Bradley-Terry model
    model = BradleyTerryModel(
        feature_dim=feature_dim,
        learning_rate=0.1,
        n_iterations=50,
        regularization=0.01
    )

    # Generate synthetic preferences
    preferences = model.generate_synthetic_preferences(
        trajectories=trajectories,
        true_reward_weights=true_weights,
        n_comparisons=200,
        noise=0.1
    )

    print(f"\nGenerated {len(preferences)} preference pairs")
    print(f"Preference distribution: {sum(p.preferred == 0 for p in preferences)} A preferred, "
          f"{sum(p.preferred == 1 for p in preferences)} B preferred")

    # Train model
    print("\nTraining Bradley-Terry model...")
    learned_weights = model.fit(preferences)

    # Evaluate
    train_accuracy = model.accuracy(preferences)
    print(f"\nTraining accuracy: {train_accuracy:.3f}")

    # Compare with true weights
    correlation = np.corrcoef(true_weights, learned_weights)[0, 1]
    print(f"Correlation with true weights: {correlation:.3f}")

    # Test on new preferences
    test_preferences = model.generate_synthetic_preferences(
        trajectories=trajectories[:20],  # Different trajectories
        true_reward_weights=true_weights,
        n_comparisons=50,
        noise=0.1
    )

    test_accuracy = model.accuracy(test_preferences)
    print(f"Test accuracy: {test_accuracy:.3f}")

    # Show some predictions
    print("\nSample predictions:")
    for i in range(min(3, len(test_preferences))):
        pref = test_preferences[i]
        pred, prob = model.predict_preference(pref.trajectory_a, pref.trajectory_b)

        # Compute returns
        return_a = model._trajectory_return(pref.trajectory_a)
        return_b = model._trajectory_return(pref.trajectory_b)

        print(f"Pair {i+1}:")
        print(f"  Traj A return: {return_a:.3f}, Traj B return: {return_b:.3f}")
        print(f"  True preference: {'A' if pref.preferred == 0 else 'B'}")
        print(f"  Predicted: {'A' if pred == 0 else 'B'} (prob={prob:.3f})")
        print(f"  Correct: {pred == pref.preferred}")


if __name__ == "__main__":
    test_bradley_terry()