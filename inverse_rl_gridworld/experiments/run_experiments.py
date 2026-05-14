"""
Experiment Runner for Inverse Reinforcement Learning
Run comprehensive experiments comparing different IRL algorithms.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple, Optional
import time
import json
import os
from datetime import datetime
import warnings

from environment.gridworld_env import create_default_gridworld, GridWorldEnv
from data.trajectory_generator import TrajectoryGenerator, Trajectory
from irl_algorithms.linear_programming_irl import LinearProgrammingIRL
from irl_algorithms.max_margin_irl import MaxMarginIRL
from irl_algorithms.max_entropy_irl import MaxEntIRL
from preference.bradley_terry import BradleyTerryModel, PreferencePair
from policy.rl_training import RLPolicyTrainer
from visualization.reward_visualizer import RewardVisualizer


class IRLExperiment:
    """
    Comprehensive IRL experiment runner.

    Attributes:
        env (GridWorldEnv): Grid world environment
        true_reward (np.ndarray): True reward function
        expert_trajectories (List[Trajectory]): Expert demonstrations
        algorithms (Dict): Dictionary of IRL algorithms to compare
        results (Dict): Experiment results
    """

    def __init__(self,
                 env: Optional[GridWorldEnv] = None,
                 true_reward: Optional[np.ndarray] = None,
                 n_expert_trajectories: int = 20,
                 max_trajectory_length: int = 50):
        """
        Initialize experiment.

        Args:
            env: Grid world environment (creates default if None)
            true_reward: True reward function (creates default if None)
            n_expert_trajectories: Number of expert trajectories to generate
            max_trajectory_length: Maximum length of expert trajectories
        """
        # Create environment if not provided
        if env is None:
            self.env = create_default_gridworld()
        else:
            self.env = env

        # Create true reward if not provided
        if true_reward is None:
            self.true_reward = np.zeros(self.env.grid_size)
            self.true_reward[self.env.grid_size[0]-1, self.env.grid_size[1]-1] = 1.0
        else:
            self.true_reward = true_reward

        self.n_expert_trajectories = n_expert_trajectories
        self.max_trajectory_length = max_trajectory_length

        # Generate expert trajectories
        self.expert_trajectories = self._generate_expert_trajectories()

        # Initialize algorithms
        self.algorithms = {}
        self._initialize_algorithms()

        # Results storage
        self.results = {
            "metadata": {
                "env_grid_size": self.env.grid_size,
                "n_expert_trajectories": n_expert_trajectories,
                "max_trajectory_length": max_trajectory_length,
                "timestamp": datetime.now().isoformat()
            },
            "algorithm_results": {},
            "comparison_metrics": {}
        }

    def _generate_expert_trajectories(self) -> List[Trajectory]:
        """Generate expert trajectories from true reward."""
        generator = TrajectoryGenerator(
            self.env,
            max_steps=self.max_trajectory_length
        )

        expert_trajs = generator.generate_expert_trajectories(
            n_trajectories=self.n_expert_trajectories,
            expert_reward=self.true_reward,
            temperature=0.3,
            discount=0.9
        )

        print(f"Generated {len(expert_trajs)} expert trajectories")
        print(f"Average trajectory length: {np.mean([t.length() for t in expert_trajs]):.1f}")
        print(f"Average total reward: {np.mean([t.get_total_reward() for t in expert_trajs]):.3f}")

        return expert_trajs

    def _initialize_algorithms(self) -> None:
        """Initialize IRL algorithms."""
        # Linear Programming IRL
        try:
            self.algorithms["LPIRL"] = LinearProgrammingIRL(
                self.env,
                discount=0.9,
                R_max=1.0,
                eps=0.01
            )
        except Exception as e:
            print(f"Failed to initialize LPIRL: {e}")

        # Maximum Margin IRL
        try:
            self.algorithms["MMIRL"] = MaxMarginIRL(
                self.env,
                discount=0.9,
                R_max=1.0,
                epsilon=0.01,
                n_iterations=10
            )
        except Exception as e:
            print(f"Failed to initialize MMIRL: {e}")

        # Maximum Entropy IRL
        try:
            self.algorithms["MaxEntIRL"] = MaxEntIRL(
                self.env,
                discount=0.9,
                learning_rate=0.1,
                n_iterations=50,
                regularization=0.01,
                temperature=1.0
            )
        except Exception as e:
            print(f"Failed to initialize MaxEntIRL: {e}")

        print(f"Initialized {len(self.algorithms)} IRL algorithms: {list(self.algorithms.keys())}")

    def run_algorithm(self, algorithm_name: str, **kwargs) -> Dict[str, Any]:
        """
        Run a specific IRL algorithm.

        Args:
            algorithm_name: Name of algorithm to run
            **kwargs: Additional arguments for algorithm

        Returns:
            Dictionary with algorithm results
        """
        if algorithm_name not in self.algorithms:
            raise ValueError(f"Algorithm {algorithm_name} not initialized.")

        print(f"\n{'='*60}")
        print(f"Running {algorithm_name}")
        print(f"{'='*60}")

        start_time = time.time()

        try:
            algorithm = self.algorithms[algorithm_name]

            # Run algorithm
            if algorithm_name == "LPIRL":
                learned_reward, learned_policy = algorithm.learn_reward_from_trajectories(
                    self.expert_trajectories, return_policy=True
                )
            elif algorithm_name == "MMIRL":
                learned_reward, learned_policy = algorithm.learn_reward_from_trajectories(
                    self.expert_trajectories, return_policy=True
                )
            elif algorithm_name == "MaxEntIRL":
                learned_reward, learned_policy = algorithm.learn_reward_from_trajectories(
                    self.expert_trajectories, return_policy=True
                )
            else:
                # Generic case
                learned_reward = algorithm.learn_reward_from_trajectories(self.expert_trajectories)
                learned_policy = None

            run_time = time.time() - start_time

            # Evaluate learned reward
            metrics = self._evaluate_reward(learned_reward, algorithm_name)

            # Train policy with learned reward
            policy_metrics = self._train_and_evaluate_policy(learned_reward, algorithm_name)

            # Combine results
            results = {
                "learned_reward": learned_reward.tolist() if isinstance(learned_reward, np.ndarray) else learned_reward,
                "learned_policy": learned_policy,
                "run_time": run_time,
                "reward_metrics": metrics,
                "policy_metrics": policy_metrics,
                "success": True
            }

            print(f"\n{algorithm_name} completed in {run_time:.2f}s")
            print(f"Reward correlation: {metrics['correlation']:.3f}")
            print(f"Policy success rate: {policy_metrics['success_rate']:.3f}")

        except Exception as e:
            run_time = time.time() - start_time
            print(f"{algorithm_name} failed: {e}")
            results = {
                "success": False,
                "error": str(e),
                "run_time": run_time
            }

        return results

    def run_all_algorithms(self) -> Dict[str, Dict[str, Any]]:
        """
        Run all initialized algorithms.

        Returns:
            Dictionary of results for each algorithm
        """
        all_results = {}

        for algorithm_name in self.algorithms:
            results = self.run_algorithm(algorithm_name)
            all_results[algorithm_name] = results

            # Store in experiment results
            self.results["algorithm_results"][algorithm_name] = results

        # Compute comparison metrics
        self._compute_comparison_metrics(all_results)

        return all_results

    def _evaluate_reward(self, learned_reward: np.ndarray, algorithm_name: str) -> Dict[str, float]:
        """
        Evaluate learned reward function.

        Args:
            learned_reward: Learned reward function
            algorithm_name: Name of algorithm (for logging)

        Returns:
            Dictionary of evaluation metrics
        """
        # Ensure shapes match
        if learned_reward.shape != self.true_reward.shape:
            # Try to reshape if possible
            if learned_reward.size == self.true_reward.size:
                learned_reward = learned_reward.reshape(self.true_reward.shape)
            else:
                raise ValueError(f"Reward shape mismatch: {learned_reward.shape} vs {self.true_reward.shape}")

        # Compute metrics
        metrics = {
            "correlation": np.corrcoef(self.true_reward.flatten(), learned_reward.flatten())[0, 1],
            "mse": np.mean((self.true_reward - learned_reward) ** 2),
            "mae": np.mean(np.abs(self.true_reward - learned_reward)),
            "learned_reward_min": float(np.min(learned_reward)),
            "learned_reward_max": float(np.max(learned_reward)),
            "learned_reward_mean": float(np.mean(learned_reward)),
            "true_reward_min": float(np.min(self.true_reward)),
            "true_reward_max": float(np.max(self.true_reward)),
            "true_reward_mean": float(np.mean(self.true_reward))
        }

        # Handle NaN correlation (e.g., constant rewards)
        if np.isnan(metrics["correlation"]):
            metrics["correlation"] = 0.0

        return metrics

    def _train_and_evaluate_policy(self,
                                   learned_reward: np.ndarray,
                                   algorithm_name: str) -> Dict[str, float]:
        """
        Train and evaluate policy using learned reward.

        Args:
            learned_reward: Learned reward function
            algorithm_name: Name of algorithm (for logging)

        Returns:
            Dictionary of policy evaluation metrics
        """
        # Initialize RL trainer
        trainer = RLPolicyTrainer(
            env=self.env,
            discount=0.9,
            learning_rate=0.1,
            epsilon=0.1,
            n_episodes=200
        )

        # Train policy using value iteration (fast and deterministic)
        try:
            policy = trainer.value_iteration(learned_reward)

            # Evaluate policy
            metrics = trainer.evaluate_policy(
                policy=policy,
                reward_grid=self.true_reward,  # Evaluate with true reward
                n_episodes=100,
                max_steps=100
            )

            # Also evaluate with learned reward for comparison
            learned_metrics = trainer.evaluate_policy(
                policy=policy,
                reward_grid=learned_reward,
                n_episodes=100,
                max_steps=100
            )

            metrics["learned_reward_mean"] = learned_metrics["mean_reward"]

        except Exception as e:
            print(f"Policy training/evaluation failed for {algorithm_name}: {e}")
            metrics = {
                "mean_reward": 0.0,
                "std_reward": 0.0,
                "success_rate": 0.0,
                "learned_reward_mean": 0.0
            }

        return metrics

    def _compute_comparison_metrics(self, all_results: Dict[str, Dict[str, Any]]) -> None:
        """Compute comparison metrics across algorithms."""
        comparison = {}

        # Only consider successful runs
        successful_algorithms = [
            name for name, results in all_results.items()
            if results.get("success", False)
        ]

        if not successful_algorithms:
            self.results["comparison_metrics"] = {"error": "No successful algorithms"}
            return

        # Compare reward quality
        correlations = []
        mses = []
        run_times = []
        success_rates = []

        for alg_name in successful_algorithms:
            results = all_results[alg_name]
            correlations.append(results["reward_metrics"]["correlation"])
            mses.append(results["reward_metrics"]["mse"])
            run_times.append(results["run_time"])
            success_rates.append(results["policy_metrics"]["success_rate"])

        comparison["best_correlation"] = {
            "algorithm": successful_algorithms[np.argmax(correlations)],
            "value": float(np.max(correlations))
        }
        comparison["best_mse"] = {
            "algorithm": successful_algorithms[np.argmin(mses)],
            "value": float(np.min(mses))
        }
        comparison["fastest"] = {
            "algorithm": successful_algorithms[np.argmin(run_times)],
            "value": float(np.min(run_times))
        }
        comparison["best_policy"] = {
            "algorithm": successful_algorithms[np.argmax(success_rates)],
            "value": float(np.max(success_rates))
        }

        comparison["summary"] = {
            "n_algorithms": len(successful_algorithms),
            "mean_correlation": float(np.mean(correlations)),
            "mean_success_rate": float(np.mean(success_rates)),
            "mean_run_time": float(np.mean(run_times))
        }

        self.results["comparison_metrics"] = comparison

    def save_results(self, output_dir: str = "results") -> str:
        """
        Save experiment results to file.

        Args:
            output_dir: Output directory

        Returns:
            Path to saved results file
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"irl_experiment_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)

        # Convert results to JSON-serializable format
        results_copy = self.results.copy()

        # Convert numpy arrays to lists
        if "algorithm_results" in results_copy:
            for alg_name, alg_results in results_copy["algorithm_results"].items():
                if "learned_reward" in alg_results and isinstance(alg_results["learned_reward"], np.ndarray):
                    alg_results["learned_reward"] = alg_results["learned_reward"].tolist()

        # Save to file
        with open(filepath, 'w') as f:
            json.dump(results_copy, f, indent=2)

        print(f"\nResults saved to {filepath}")
        return filepath

    def plot_results(self, output_dir: str = "results") -> None:
        """
        Generate plots of experiment results.

        Args:
            output_dir: Output directory for plots
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Only plot successful algorithms
        successful_algorithms = [
            name for name, results in self.results["algorithm_results"].items()
            if results.get("success", False)
        ]

        if not successful_algorithms:
            print("No successful algorithms to plot.")
            return

        # Create visualizer
        visualizer = RewardVisualizer()

        # 1. Plot true reward
        fig = visualizer.plot_reward_grid(
            self.true_reward,
            title="True Reward Function",
            show=False
        )
        plt.savefig(os.path.join(output_dir, "true_reward.png"), dpi=150, bbox_inches='tight')
        plt.close()

        # 2. Plot learned rewards
        for alg_name in successful_algorithms:
            results = self.results["algorithm_results"][alg_name]
            learned_reward = np.array(results["learned_reward"])

            fig = visualizer.plot_reward_grid(
                learned_reward,
                title=f"Learned Reward: {alg_name}",
                show=False
            )
            plt.savefig(os.path.join(output_dir, f"learned_reward_{alg_name}.png"),
                       dpi=150, bbox_inches='tight')
            plt.close()

        # 3. Plot comparison bar chart
        self._plot_comparison_bar_chart(successful_algorithms, output_dir)

        # 4. Plot reward correlation scatter plot
        self._plot_correlation_scatter(successful_algorithms, output_dir)

        print(f"\nPlots saved to {output_dir}/")

    def _plot_comparison_bar_chart(self, algorithms: List[str], output_dir: str) -> None:
        """Create bar chart comparing algorithms."""
        metrics_to_plot = ["correlation", "success_rate", "run_time"]
        metric_names = ["Reward Correlation", "Policy Success Rate", "Run Time (s)"]
        scaling = [1.0, 1.0, 1.0]  # No scaling for these

        n_metrics = len(metrics_to_plot)
        bar_width = 0.8 / n_metrics
        indices = np.arange(len(algorithms))

        fig, axes = plt.subplots(1, n_metrics, figsize=(5*n_metrics, 6))

        if n_metrics == 1:
            axes = [axes]

        for i, (metric, metric_name, scale) in enumerate(zip(metrics_to_plot, metric_names, scaling)):
            values = []

            for alg_name in algorithms:
                results = self.results["algorithm_results"][alg_name]

                if metric == "correlation":
                    values.append(results["reward_metrics"][metric] * scale)
                elif metric == "success_rate":
                    values.append(results["policy_metrics"][metric] * scale)
                elif metric == "run_time":
                    values.append(results[metric] * scale)

            ax = axes[i]
            bars = ax.bar(indices + i*bar_width, values, bar_width,
                         label=metric_name)

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)

            ax.set_xlabel('Algorithm')
            ax.set_ylabel(metric_name)
            ax.set_title(metric_name)
            ax.set_xticks(indices + bar_width * (n_metrics - 1) / 2)
            ax.set_xticklabels(algorithms, rotation=45, ha='right')

            # Set y-limits appropriately
            if metric == "correlation":
                ax.set_ylim(-0.1, 1.1)
            elif metric == "success_rate":
                ax.set_ylim(-0.1, 1.1)

        plt.suptitle("IRL Algorithm Comparison", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "algorithm_comparison.png"),
                   dpi=150, bbox_inches='tight')
        plt.close()

    def _plot_correlation_scatter(self, algorithms: List[str], output_dir: str) -> None:
        """Create scatter plot of true vs learned rewards."""
        n_algorithms = len(algorithms)
        n_cols = min(3, n_algorithms)
        n_rows = (n_algorithms + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
        if n_algorithms == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        true_reward_flat = self.true_reward.flatten()

        for i, alg_name in enumerate(algorithms):
            ax = axes[i]
            results = self.results["algorithm_results"][alg_name]
            learned_reward = np.array(results["learned_reward"]).flatten()

            correlation = results["reward_metrics"]["correlation"]

            ax.scatter(true_reward_flat, learned_reward, alpha=0.6, s=20)

            # Add identity line
            lims = [
                np.min([ax.get_xlim(), ax.get_ylim()]),
                np.max([ax.get_xlim(), ax.get_ylim()]),
            ]
            ax.plot(lims, lims, 'k--', alpha=0.3, linewidth=1)

            ax.set_xlabel('True Reward')
            ax.set_ylabel('Learned Reward')
            ax.set_title(f'{alg_name}\nCorrelation: {correlation:.3f}')
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(len(algorithms), len(axes)):
            axes[i].set_visible(False)

        plt.suptitle("True vs Learned Reward Comparison", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "reward_correlation_scatter.png"),
                   dpi=150, bbox_inches='tight')
        plt.close()

    def print_summary(self) -> None:
        """Print experiment summary."""
        print("\n" + "="*60)
        print("EXPERIMENT SUMMARY")
        print("="*60)

        print(f"\nEnvironment: {self.env.grid_size} grid")
        print(f"Expert trajectories: {self.n_expert_trajectories}")
        print(f"True reward: goal at ({self.env.grid_size[0]-1}, {self.env.grid_size[1]-1})")

        print("\nAlgorithm Results:")
        print("-" * 40)

        for alg_name, results in self.results["algorithm_results"].items():
            if results.get("success", False):
                reward_metrics = results["reward_metrics"]
                policy_metrics = results["policy_metrics"]

                print(f"\n{alg_name}:")
                print(f"  Run time: {results['run_time']:.2f}s")
                print(f"  Reward correlation: {reward_metrics['correlation']:.3f}")
                print(f"  Reward MSE: {reward_metrics['mse']:.4f}")
                print(f"  Policy success rate: {policy_metrics['success_rate']:.3f}")
                print(f"  Policy mean reward: {policy_metrics['mean_reward']:.3f}")
            else:
                print(f"\n{alg_name}: FAILED")
                print(f"  Error: {results.get('error', 'Unknown error')}")

        # Print comparison
        if self.results["comparison_metrics"] and "error" not in self.results["comparison_metrics"]:
            print("\n" + "-" * 40)
            print("BEST PERFORMERS:")
            comp = self.results["comparison_metrics"]

            if "best_correlation" in comp:
                print(f"  Best reward correlation: {comp['best_correlation']['algorithm']} "
                      f"({comp['best_correlation']['value']:.3f})")

            if "best_policy" in comp:
                print(f"  Best policy success: {comp['best_policy']['algorithm']} "
                      f"({comp['best_policy']['value']:.3f})")

            if "fastest" in comp:
                print(f"  Fastest algorithm: {comp['fastest']['algorithm']} "
                      f"({comp['fastest']['value']:.2f}s)")

        print("\n" + "="*60)


def run_comprehensive_experiment():
    """Run a comprehensive IRL experiment."""
    print("="*70)
    print("COMPREHENSIVE INVERSE REINFORCEMENT LEARNING EXPERIMENT")
    print("="*70)

    # Create environment with custom configuration
    grid_size = (6, 6)
    obstacles = [(1, 1), (2, 2), (3, 3), (4, 1)]
    terminal_states = {(5, 5): 1.0, (0, 5): -1.0}  # Positive goal and negative trap
    start_state = (0, 0)

    env = GridWorldEnv(
        grid_size=grid_size,
        obstacles=obstacles,
        terminal_states=terminal_states,
        start_state=start_state,
        noise=0.1
    )

    # Create complex true reward
    true_reward = np.full(grid_size, -0.01)
    true_reward[5, 5] = 1.0  # Goal
    true_reward[0, 5] = -1.0  # Trap
    true_reward[2, 4] = 0.5  # Subgoal
    true_reward[4, 2] = 0.3  # Another subgoal

    # Create experiment
    experiment = IRLExperiment(
        env=env,
        true_reward=true_reward,
        n_expert_trajectories=30,
        max_trajectory_length=60
    )

    # Run all algorithms
    print("\nRunning all IRL algorithms...")
    all_results = experiment.run_all_algorithms()

    # Print summary
    experiment.print_summary()

    # Save results
    results_dir = "experiment_results"
    experiment.save_results(results_dir)

    # Generate plots
    print("\nGenerating plots...")
    experiment.plot_results(results_dir)

    print("\nExperiment completed successfully!")
    print(f"Results saved to {results_dir}/")

    return experiment


def run_quick_demo():
    """Run a quick demo with default settings."""
    print("="*60)
    print("QUICK IRL DEMO")
    print("="*60)

    # Quick experiment with default settings
    experiment = IRLExperiment(
        n_expert_trajectories=10,
        max_trajectory_length=40
    )

    # Try each algorithm
    for alg_name in ["LPIRL", "MaxEntIRL"]:  # Skip MMIRL for quick demo
        if alg_name in experiment.algorithms:
            experiment.run_algorithm(alg_name)

    experiment.print_summary()

    print("\nDemo completed!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run IRL experiments")
    parser.add_argument("--mode", choices=["full", "demo", "quick"],
                       default="demo",
                       help="Experiment mode: full (comprehensive), demo (default), quick")
    parser.add_argument("--output", type=str, default="experiment_results",
                       help="Output directory for results")

    args = parser.parse_args()

    try:
        if args.mode == "full":
            experiment = run_comprehensive_experiment()
        elif args.mode == "demo":
            run_quick_demo()
        else:
            # Quick mode - minimal output
            print("Running quick test...")
            from environment.gridworld_env import create_default_gridworld
            env = create_default_gridworld()
            print(f"Environment created: {env.grid_size} grid")
            env.render()

    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
    except Exception as e:
        print(f"\nExperiment failed with error: {e}")
        import traceback
        traceback.print_exc()