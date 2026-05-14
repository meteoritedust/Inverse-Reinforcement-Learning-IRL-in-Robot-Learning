"""
Utility Helper Functions for Inverse Reinforcement Learning
Common utilities for data processing, metrics, saving/loading, etc.
"""

import numpy as np
import pickle
import json
import yaml
import os
import random
import time
from typing import Any, Dict, List, Tuple, Optional, Union, Callable
import warnings
from datetime import datetime
import hashlib

from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import Trajectory


def set_random_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    # Note: PyTorch/TensorFlow seeds would be set here if those libraries were used


def normalize_reward(reward: np.ndarray,
                     method: str = "standard",
                     eps: float = 1e-8) -> np.ndarray:
    """
    Normalize reward function.

    Args:
        reward: Reward array
        method: Normalization method:
                "standard": (reward - mean) / std
                "minmax": (reward - min) / (max - min)
                "unit_norm": reward / (norm + eps)
                "softmax": exp(reward) / sum(exp(reward))
        eps: Small constant to avoid division by zero

    Returns:
        Normalized reward
    """
    if method == "standard":
        mean = np.mean(reward)
        std = np.std(reward)
        if std < eps:
            return np.zeros_like(reward)
        return (reward - mean) / (std + eps)

    elif method == "minmax":
        min_val = np.min(reward)
        max_val = np.max(reward)
        if max_val - min_val < eps:
            return np.zeros_like(reward)
        return (reward - min_val) / (max_val - min_val + eps)

    elif method == "unit_norm":
        norm = np.linalg.norm(reward)
        if norm < eps:
            return np.zeros_like(reward)
        return reward / (norm + eps)

    elif method == "softmax":
        # Shift for numerical stability
        reward_shifted = reward - np.max(reward)
        exp_reward = np.exp(reward_shifted)
        return exp_reward / (np.sum(exp_reward) + eps)

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def compute_reward_metrics(true_reward: np.ndarray,
                           learned_reward: np.ndarray) -> Dict[str, float]:
    """
    Compute metrics comparing true and learned rewards.

    Args:
        true_reward: True reward function
        learned_reward: Learned reward function

    Returns:
        Dictionary of metrics
    """
    # Flatten arrays
    true_flat = true_reward.flatten()
    learned_flat = learned_reward.flatten()

    # Ensure same shape
    if true_flat.shape != learned_flat.shape:
        if true_flat.size == learned_flat.size:
            learned_flat = learned_flat.reshape(true_flat.shape)
        else:
            raise ValueError(f"Shape mismatch: {true_reward.shape} vs {learned_reward.shape}")

    metrics = {}

    # Correlation
    corr_matrix = np.corrcoef(true_flat, learned_flat)
    metrics["correlation"] = corr_matrix[0, 1] if not np.isnan(corr_matrix[0, 1]) else 0.0

    # Mean Squared Error
    metrics["mse"] = np.mean((true_flat - learned_flat) ** 2)

    # Mean Absolute Error
    metrics["mae"] = np.mean(np.abs(true_flat - learned_flat))

    # Root Mean Squared Error
    metrics["rmse"] = np.sqrt(metrics["mse"])

    # R-squared
    ss_res = np.sum((true_flat - learned_flat) ** 2)
    ss_tot = np.sum((true_flat - np.mean(true_flat)) ** 2)
    metrics["r2"] = 1 - ss_res / (ss_tot + 1e-10)

    # Cosine similarity
    dot_product = np.dot(true_flat, learned_flat)
    norm_true = np.linalg.norm(true_flat)
    norm_learned = np.linalg.norm(learned_flat)
    metrics["cosine_similarity"] = dot_product / (norm_true * norm_learned + 1e-10)

    # Max absolute difference
    metrics["max_abs_error"] = np.max(np.abs(true_flat - learned_flat))

    # Mean signed difference (bias)
    metrics["bias"] = np.mean(learned_flat - true_flat)

    # Signal-to-noise ratio (if learned reward is considered signal)
    signal_power = np.mean(learned_flat ** 2)
    noise_power = metrics["mse"]
    metrics["snr_db"] = 10 * np.log10(signal_power / (noise_power + 1e-10))

    return metrics


def compute_policy_metrics(env: GridWorldEnv,
                           policy: Dict[Tuple[int, int], Dict[Action, float]],
                           true_reward: np.ndarray,
                           n_episodes: int = 100,
                           max_steps: int = 100) -> Dict[str, float]:
    """
    Compute metrics for a policy.

    Args:
        env: Environment
        policy: Policy to evaluate
        true_reward: True reward function for evaluation
        n_episodes: Number of evaluation episodes
        max_steps: Maximum steps per episode

    Returns:
        Dictionary of policy metrics
    """
    total_rewards = []
    episode_lengths = []
    success_count = 0

    for _ in range(n_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done and steps < max_steps:
            # Get action from policy
            if state not in policy:
                # State not in policy, use random
                action = np.random.choice(list(Action))
            else:
                # Sample action according to policy
                action_probs = list(policy[state].values())
                actions = list(policy[state].keys())
                action = np.random.choice(actions, p=action_probs)

            # Take action
            next_state, reward, done, _ = env.step(action)

            # Use true reward
            if not done:
                reward = true_reward[next_state]

            total_reward += reward
            steps += 1
            state = next_state

            if done:
                success_count += 1

        total_rewards.append(total_reward)
        episode_lengths.append(steps)

    metrics = {
        "mean_reward": float(np.mean(total_rewards)),
        "std_reward": float(np.std(total_rewards)),
        "median_reward": float(np.median(total_rewards)),
        "min_reward": float(np.min(total_rewards)),
        "max_reward": float(np.max(total_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "success_rate": float(success_count / n_episodes),
        "efficiency": float(np.mean(total_rewards) / (np.mean(episode_lengths) + 1e-10))
    }

    return metrics


def save_data(data: Any, filename: str, format: str = "pickle") -> None:
    """
    Save data to file.

    Args:
        data: Data to save
        filename: Output filename
        format: File format: "pickle", "json", "npy", "npz"
    """
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.',
               exist_ok=True)

    if format == "pickle":
        with open(filename, 'wb') as f:
            pickle.dump(data, f)

    elif format == "json":
        # Convert data to JSON-serializable format
        def convert_for_json(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {str(k): convert_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_for_json(item) for item in obj]
            elif hasattr(obj, '__dict__'):
                return convert_for_json(obj.__dict__)
            else:
                return obj

        json_data = convert_for_json(data)
        with open(filename, 'w') as f:
            json.dump(json_data, f, indent=2)

    elif format == "npy":
        if isinstance(data, np.ndarray):
            np.save(filename, data)
        else:
            raise ValueError("Data must be numpy array for .npy format")

    elif format == "npz":
        if isinstance(data, dict):
            np.savez(filename, **data)
        else:
            raise ValueError("Data must be dict for .npz format")

    else:
        raise ValueError(f"Unknown format: {format}")

    print(f"Data saved to {filename}")


def load_data(filename: str, format: str = "pickle") -> Any:
    """
    Load data from file.

    Args:
        filename: Input filename
        format: File format: "pickle", "json", "npy", "npz"

    Returns:
        Loaded data
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")

    if format == "pickle":
        with open(filename, 'rb') as f:
            return pickle.load(f)

    elif format == "json":
        with open(filename, 'r') as f:
            return json.load(f)

    elif format == "npy":
        return np.load(filename, allow_pickle=True)

    elif format == "npz":
        return dict(np.load(filename, allow_pickle=True))

    else:
        raise ValueError(f"Unknown format: {format}")


def save_experiment_config(config: Dict[str, Any], filename: str) -> None:
    """
    Save experiment configuration.

    Args:
        config: Configuration dictionary
        filename: Output filename
    """
    # Add metadata
    config_with_meta = {
        "experiment_config": config,
        "metadata": {
            "save_time": datetime.now().isoformat(),
            "python_version": os.sys.version,
            "hash": hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
        }
    }

    save_data(config_with_meta, filename, format="json")
    print(f"Configuration saved to {filename}")


def load_experiment_config(filename: str) -> Dict[str, Any]:
    """
    Load experiment configuration.

    Args:
        filename: Input filename

    Returns:
        Configuration dictionary
    """
    data = load_data(filename, format="json")
    return data.get("experiment_config", data)


def compute_feature_counts(trajectories: List[Trajectory],
                          feature_dim: int,
                          discount: float = 1.0) -> np.ndarray:
    """
    Compute feature counts from trajectories.

    Args:
        trajectories: List of trajectories
        feature_dim: Dimension of feature vectors
        discount: Discount factor

    Returns:
        Feature counts vector
    """
    feature_counts = np.zeros(feature_dim)

    for trajectory in trajectories:
        discount_factor = 1.0
        for features in trajectory.features:
            feature_counts += discount_factor * features
            discount_factor *= discount

    # Average over trajectories
    if trajectories:
        feature_counts /= len(trajectories)

    return feature_counts


def compute_state_visitation(trajectories: List[Trajectory],
                            grid_size: Tuple[int, int]) -> np.ndarray:
    """
    Compute state visitation frequencies.

    Args:
        trajectories: List of trajectories
        grid_size: Size of the grid

    Returns:
        State visitation matrix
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


def compute_action_distribution(trajectories: List[Trajectory]) -> Dict[Action, float]:
    """
    Compute action distribution from trajectories.

    Args:
        trajectories: List of trajectories

    Returns:
        Dictionary mapping actions to probabilities
    """
    action_counts = {action: 0 for action in Action}
    total_actions = 0

    for trajectory in trajectories:
        for action in trajectory.actions:
            if action is not None:
                action_counts[action] += 1
                total_actions += 1

    if total_actions > 0:
        action_probs = {action: count / total_actions
                       for action, count in action_counts.items()}
    else:
        action_probs = {action: 1.0 / len(Action) for action in Action}

    return action_probs


def create_reward_from_preferences(trajectories: List[Trajectory],
                                  preferences: List[Tuple[int, int, int]],
                                  feature_dim: int,
                                  learning_rate: float = 0.1,
                                  n_iterations: int = 100) -> np.ndarray:
    """
    Create reward function from pairwise preferences using simple gradient descent.

    Args:
        trajectories: List of trajectories
        preferences: List of (idx_a, idx_b, preference) where preference=0 if a>b, 1 if b>a
        feature_dim: Dimension of feature vectors
        learning_rate: Learning rate
        n_iterations: Number of gradient descent iterations

    Returns:
        Reward weights
    """
    # Compute feature expectations for each trajectory
    traj_features = []
    for trajectory in trajectories:
        features = np.zeros(feature_dim)
        for feat in trajectory.features:
            features += feat
        traj_features.append(features)

    # Initialize weights
    weights = np.zeros(feature_dim)

    # Gradient descent
    for iteration in range(n_iterations):
        grad = np.zeros(feature_dim)

        for idx_a, idx_b, pref in preferences:
            feat_a = traj_features[idx_a]
            feat_b = traj_features[idx_b]

            # Compute probability according to Bradley-Terry model
            diff = np.dot(weights, feat_a - feat_b)
            prob_a_better = 1.0 / (1.0 + np.exp(-diff))

            if pref == 0:  # a preferred
                grad += (1 - prob_a_better) * (feat_a - feat_b)
            else:  # b preferred
                grad += prob_a_better * (feat_b - feat_a)

        # Update
        weights += learning_rate * grad

        # Optional: decay learning rate
        learning_rate *= 0.995

    return weights


def timer(func: Callable) -> Callable:
    """
    Decorator to time function execution.

    Args:
        func: Function to time

    Returns:
        Wrapped function
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} executed in {end_time - start_time:.4f} seconds")
        return result
    return wrapper


class ProgressBar:
    """
    Simple progress bar for iterative processes.
    """

    def __init__(self, total: int, description: str = "Progress", width: int = 40):
        """
        Initialize progress bar.

        Args:
            total: Total number of iterations
            description: Description text
            width: Width of progress bar in characters
        """
        self.total = total
        self.description = description
        self.width = width
        self.start_time = time.time()

    def update(self, iteration: int) -> None:
        """
        Update progress bar.

        Args:
            iteration: Current iteration (0-indexed)
        """
        progress = (iteration + 1) / self.total
        bar_length = int(self.width * progress)
        bar = '█' * bar_length + '░' * (self.width - bar_length)

        elapsed = time.time() - self.start_time
        if progress > 0:
            estimated_total = elapsed / progress
            remaining = estimated_total - elapsed
            time_str = f"{elapsed:.1f}s<{remaining:.1f}s"
        else:
            time_str = f"{elapsed:.1f}s"

        print(f"\r{self.description}: |{bar}| {iteration + 1}/{self.total} "
              f"({progress*100:.1f}%) {time_str}", end='')

    def finish(self) -> None:
        """Finish progress bar."""
        elapsed = time.time() - self.start_time
        print(f"\nCompleted in {elapsed:.2f} seconds")


def test_helpers():
    """Test utility functions."""
    print("Testing Utility Helpers")
    print("=" * 50)

    # Test random seed
    set_random_seed(42)
    rand1 = np.random.randn(5)
    set_random_seed(42)
    rand2 = np.random.randn(5)
    assert np.allclose(rand1, rand2), "Random seed not working"
    print("✓ Random seed test passed")

    # Test reward normalization
    reward = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    normalized = normalize_reward(reward, method="standard")
    assert np.allclose(np.mean(normalized), 0.0, atol=1e-10), "Standard normalization failed"
    assert np.allclose(np.std(normalized), 1.0, atol=1e-10), "Standard normalization failed"
    print("✓ Reward normalization test passed")

    # Test reward metrics
    true_reward = np.array([[1.0, 0.0], [0.0, 1.0]])
    learned_reward = np.array([[0.9, 0.1], [0.1, 0.9]])
    metrics = compute_reward_metrics(true_reward, learned_reward)
    assert "correlation" in metrics
    assert "mse" in metrics
    assert metrics["correlation"] > 0.9  # Should be highly correlated
    print("✓ Reward metrics test passed")

    # Test data saving/loading
    test_data = {"array": np.array([1, 2, 3]), "number": 42, "string": "test"}
    save_data(test_data, "test_save.pickle", format="pickle")
    loaded_data = load_data("test_save.pickle", format="pickle")
    assert np.array_equal(test_data["array"], loaded_data["array"])
    assert test_data["number"] == loaded_data["number"]
    assert test_data["string"] == loaded_data["string"]
    print("✓ Data save/load test passed")

    # Clean up
    if os.path.exists("test_save.pickle"):
        os.remove("test_save.pickle")

    # Test progress bar
    print("\nTesting progress bar:")
    pb = ProgressBar(total=10, description="Testing")
    for i in range(10):
        pb.update(i)
        time.sleep(0.05)  # Small delay to see progress
    pb.finish()

    print("\nAll helper tests completed successfully!")


if __name__ == "__main__":
    test_helpers()