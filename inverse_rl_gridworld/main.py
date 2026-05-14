#!/usr/bin/env python3
"""
Main entry point for Inverse Reinforcement Learning for Grid-world project.

This script provides a command-line interface to run experiments,
visualize results, and test individual components of the IRL system.
"""

import argparse
import sys
import os

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_environment_demo():
    """Run gridworld environment demo."""
    from environment.gridworld_env import create_default_gridworld

    print("="*60)
    print("GridWorld Environment Demo")
    print("="*60)

    env = create_default_gridworld()
    print(f"Environment created: {env.grid_size} grid")
    print(f"Obstacles: {env.obstacles}")
    print(f"Terminal states: {env.terminal_states}")
    print(f"Start state: {env.start_state}")

    print("\nInitial state:")
    env.render()

    # Take some random steps
    print("\nTaking random steps...")
    env.reset()
    for i in range(5):
        import numpy as np
        from environment.gridworld_env import Action
        action = np.random.choice(list(Action))
        next_state, reward, done, info = env.step(action)
        print(f"Step {i+1}: Action={action.name}, State={next_state}, "
              f"Reward={reward:.3f}, Done={done}")
        if done:
            break

    print("\nFinal state:")
    env.render()


def run_trajectory_demo():
    """Run trajectory generation demo."""
    from environment.gridworld_env import create_default_gridworld
    from data.trajectory_generator import TrajectoryGenerator

    print("="*60)
    print("Trajectory Generation Demo")
    print("="*60)

    env = create_default_gridworld()
    generator = TrajectoryGenerator(env, max_steps=20)

    # Generate random trajectories
    trajectories = generator.generate_trajectories(3)
    print(f"Generated {len(trajectories)} trajectories:")

    for i, traj in enumerate(trajectories):
        print(f"\nTrajectory {i+1}:")
        print(f"  Length: {traj.length()} steps")
        print(f"  Total reward: {traj.get_total_reward():.3f}")
        print(f"  States visited: {len(set(traj.states))}")

        # Show first few steps
        if traj.length() > 0:
            print("  First 3 steps:")
            for j in range(min(3, traj.length())):
                state = traj.states[j]
                action = traj.actions[j] if j < len(traj.actions) else None
                reward = traj.rewards[j] if j < len(traj.rewards) else 0.0
                action_name = action.name if action else "None"
                print(f"    Step {j}: State={state}, Action={action_name}, "
                      f"Reward={reward:.3f}")


def run_irl_algorithm_demo(algorithm: str):
    """Run specific IRL algorithm demo."""
    from environment.gridworld_env import create_default_gridworld
    from data.trajectory_generator import TrajectoryGenerator
    from utils.helpers import compute_reward_metrics

    print("="*60)
    print(f"{algorithm} Demo")
    print("="*60)

    # Create environment and expert trajectories
    env = create_default_gridworld()
    generator = TrajectoryGenerator(env, max_steps=30)

    # True reward (goal at bottom-right)
    true_reward = np.zeros(env.grid_size)
    true_reward[4, 4] = 1.0

    # Generate expert trajectories
    expert_trajs = generator.generate_expert_trajectories(
        n_trajectories=10,
        expert_reward=true_reward,
        temperature=0.3,
        discount=0.9
    )

    print(f"Generated {len(expert_trajs)} expert trajectories")

    # Run IRL algorithm
    if algorithm == "LPIRL":
        from irl_algorithms.linear_programming_irl import LinearProgrammingIRL
        irl = LinearProgrammingIRL(env, discount=0.9, R_max=1.0, eps=0.01)
        learned_reward, learned_policy = irl.learn_reward_from_trajectories(
            expert_trajs, return_policy=True
        )

    elif algorithm == "MMIRL":
        from irl_algorithms.max_margin_irl import MaxMarginIRL
        irl = MaxMarginIRL(env, discount=0.9, R_max=1.0, epsilon=0.01, n_iterations=10)
        learned_reward, learned_policy = irl.learn_reward_from_trajectories(
            expert_trajs, return_policy=True
        )

    elif algorithm == "MaxEntIRL":
        from irl_algorithms.max_entropy_irl import MaxEntIRL
        irl = MaxEntIRL(env, discount=0.9, learning_rate=0.1, n_iterations=30)
        learned_reward, learned_policy = irl.learn_reward_from_trajectories(
            expert_trajs, return_policy=True
        )

    else:
        print(f"Unknown algorithm: {algorithm}")
        return

    # Evaluate
    metrics = compute_reward_metrics(true_reward, learned_reward)
    print(f"\n{algorithm} Results:")
    print(f"  Reward correlation: {metrics['correlation']:.3f}")
    print(f"  Reward MSE: {metrics['mse']:.4f}")
    print(f"  Goal state (4,4): True={true_reward[4,4]:.3f}, "
          f"Learned={learned_reward[4,4]:.3f}")

    # Visualize
    from visualization.reward_visualizer import RewardVisualizer
    visualizer = RewardVisualizer()

    print("\nGenerating visualization...")
    fig = visualizer.plot_reward_comparison(
        true_reward,
        {algorithm: learned_reward},
        title=f"{algorithm}: True vs Learned Reward",
        show=False
    )
    visualizer.save_figure(fig, f"{algorithm}_demo.png")
    print(f"Visualization saved to {algorithm}_demo.png")


def run_bradley_terry_demo():
    """Run Bradley-Terry preference model demo."""
    from environment.gridworld_env import GridWorldEnv
    from data.trajectory_generator import TrajectoryGenerator
    from preference.bradley_terry import BradleyTerryModel, PreferencePair

    print("="*60)
    print("Bradley-Terry Preference Model Demo (Large Grid)")
    print("="*60)

    # Create a larger 10x10 environment
    grid_size = (10, 10)
    obstacles = [(2, 2), (2, 3), (2, 4), (5, 5), (6, 5), (7, 5), (3, 8), (4, 8)]
    terminal_states = {(9, 9): 1.0}
    start_state = (0, 0)
    reward_grid = np.full(grid_size, -0.01)

    env = GridWorldEnv(
        grid_size=grid_size,
        obstacles=obstacles,
        terminal_states=terminal_states,
        start_state=start_state,
        reward_grid=reward_grid,
        noise=0.1
    )
    
    # Increase max_steps to allow agent to reach the goal in a larger grid
    generator = TrajectoryGenerator(env, max_steps=50)
    
    # Generate more trajectories to cover the larger state space
    trajectories = generator.generate_trajectories(150)

    # Create feature dimension
    feature_dim = env.grid_size[0] * env.grid_size[1]

    # Create true reward weights (goal at bottom-right)
    true_weights = np.zeros(feature_dim)
    goal_idx = 9 * env.grid_size[1] + 9  # Update goal index for 10x10
    true_weights[goal_idx] = 1.0

    # Common training parameters
    n_queries_total = 200  # Increase queries for larger state space
    batch_size = 40
    learning_rate = 0.1
    n_iterations = 50      # Increase iterations for convergence
    regularization = 0.01

    # Arrays to store learning curve data
    queries_history = list(range(batch_size, n_queries_total + 1, batch_size))
    random_correlations = []
    active_correlations = []

    # ==========================================
    # 1. RANDOM PREFERENCE LEARNING (BASELINE)
    # ==========================================
    print("\n" + "-"*40)
    print("Baseline: Random Preference Learning")
    print("-" * 40)
    
    # Generate all random preferences at once to simulate a static pool
    temp_model = BradleyTerryModel(feature_dim=feature_dim)
    all_random_preferences = temp_model.generate_synthetic_preferences(
        trajectories=trajectories,
        true_reward_weights=true_weights,
        n_comparisons=n_queries_total,
        noise=0.1
    )
    
    random_preferences_subset = []
    for i in range(0, n_queries_total, batch_size):
        # Add a new batch of random preferences
        random_preferences_subset.extend(all_random_preferences[i:i+batch_size])
        
        # Train model from scratch on the current subset
        random_model = BradleyTerryModel(
            feature_dim=feature_dim,
            learning_rate=learning_rate,
            n_iterations=n_iterations,
            regularization=regularization
        )
        learned_weights = random_model.fit(random_preferences_subset)
        
        # Evaluate
        corr = np.corrcoef(true_weights, learned_weights)[0, 1]
        random_correlations.append(corr)
        print(f"Random Iteration {i//batch_size + 1}: Queries={len(random_preferences_subset)}, Correlation={corr:.3f}")

    # ==========================================
    # 2. ACTIVE PREFERENCE LEARNING
    # ==========================================
    print("\n" + "-"*40)
    print("Proposed: Active Preference Learning")
    print("-" * 40)
    
    # Initialize model for active learning
    active_model = BradleyTerryModel(
        feature_dim=feature_dim,
        learning_rate=learning_rate,
        n_iterations=n_iterations,
        regularization=regularization
    )
    
    active_preferences = []
    
    for i in range(0, n_queries_total, batch_size):
        # 1. Select most informative queries based on current model uncertainty
        selected_pairs = active_model.select_queries_actively(
            trajectories=trajectories, 
            n_queries=batch_size, 
            n_candidates=200
        )
        
        # 2. Generate synthetic labels for these actively selected pairs
        original_weights = active_model.reward_weights.copy()
        active_model.reward_weights = true_weights
        
        for idx_a, idx_b in selected_pairs:
            traj_a = trajectories[idx_a]
            traj_b = trajectories[idx_b]
            
            # Compute true preference with noise
            true_prob = active_model.compute_preference_probability(traj_a, traj_b)
            preferred = 1 if (true_prob > 0.5) ^ (np.random.random() < 0.1) else 0
            
            active_preferences.append(PreferencePair(
                trajectory_a=traj_a,
                trajectory_b=traj_b,
                preferred=preferred
            ))
            
        active_model.reward_weights = original_weights
        
        # 3. Retrain from scratch on the augmented active dataset
        active_model = BradleyTerryModel(
            feature_dim=feature_dim,
            learning_rate=learning_rate,
            n_iterations=n_iterations,
            regularization=regularization
        )
        active_learned_weights = active_model.fit(active_preferences)
        
        # 4. Evaluate
        corr = np.corrcoef(true_weights, active_learned_weights)[0, 1]
        active_correlations.append(corr)
        print(f"Active Iteration {i//batch_size + 1}: Queries={len(active_preferences)}, Correlation={corr:.3f}")

    print(f"\nFinal Correlation (Random): {random_correlations[-1]:.3f}")
    print(f"Final Correlation (Active): {active_correlations[-1]:.3f}")
    print(f"Improvement: {active_correlations[-1] - random_correlations[-1]:+.3f}")

    # ==========================================
    # 3. VISUALIZATIONS
    # ==========================================
    import matplotlib.pyplot as plt
    from visualization.reward_visualizer import RewardVisualizer
    
    # 3.1 Plot Learning Curve
    plt.figure(figsize=(8, 5))
    plt.plot(queries_history, random_correlations, 'o-', label='Baseline (Random)', linewidth=2)
    plt.plot(queries_history, active_correlations, 's-', label='Proposed (Active)', linewidth=2)
    plt.title('Preference Learning Efficiency: Random vs. Active', fontsize=14)
    plt.xlabel('Number of Preference Queries', fontsize=12)
    plt.ylabel('Correlation with True Reward', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig('active_learning_curve.png', dpi=300)
    plt.close()
    print("\nLearning curve saved to active_learning_curve.png")

    # 3.2 Convert weights to grid for visualization
    learned_reward = np.zeros(env.grid_size)
    active_learned_reward = np.zeros(env.grid_size)
    for i in range(feature_dim):
        r = i // env.grid_size[1]
        c = i % env.grid_size[1]
        learned_reward[r, c] = learned_weights[i]
        active_learned_reward[r, c] = active_learned_weights[i]

    true_reward = np.zeros(env.grid_size)
    true_reward[9, 9] = 1.0  # Update true reward goal index for 10x10

    visualizer = RewardVisualizer()
    fig = visualizer.plot_reward_comparison(
        true_reward,
        {"BT-Random": learned_reward, "BT-Active": active_learned_reward},
        title="Bradley-Terry: Random vs Active Learning",
        show=False
    )
    visualizer.save_figure(fig, "bradley_terry_demo.png")
    print(f"Visualization saved to bradley_terry_demo.png")


def run_rl_training_demo():
    """Run RL policy training demo."""
    from environment.gridworld_env import create_default_gridworld
    from policy.rl_training import RLPolicyTrainer

    print("="*60)
    print("RL Policy Training Demo")
    print("="*60)

    env = create_default_gridworld()

    # Create reward function
    reward_grid = np.zeros(env.grid_size)
    reward_grid[4, 4] = 1.0  # Goal

    print(f"Reward: goal at (4,4) with reward {reward_grid[4,4]}")

    # Train using different algorithms
    algorithms = ["value_iteration", "policy_iteration", "q_learning"]

    for alg in algorithms:
        print(f"\nTraining with {alg}...")

        if alg == "q_learning":
            trainer = RLPolicyTrainer(
                env=env,
                discount=0.9,
                learning_rate=0.2,
                epsilon=0.3,
                n_episodes=200
            )
        else:
            trainer = RLPolicyTrainer(env=env, discount=0.9)

        if alg == "value_iteration":
            policy = trainer.value_iteration(reward_grid)
        elif alg == "policy_iteration":
            policy = trainer.policy_iteration(reward_grid)
        elif alg == "q_learning":
            policy = trainer.q_learning(reward_grid)

        # Evaluate
        metrics = trainer.evaluate_policy(policy, reward_grid, n_episodes=50)
        print(f"  Success rate: {metrics['success_rate']:.3f}")
        print(f"  Mean reward: {metrics['mean_reward']:.3f}")

    # Visualize value iteration policy
    trainer = RLPolicyTrainer(env=env)
    policy = trainer.value_iteration(reward_grid)

    from visualization.reward_visualizer import RewardVisualizer
    visualizer = RewardVisualizer()

    fig = visualizer.plot_policy(
        policy,
        env.grid_size,
        title="Optimal Policy (Value Iteration)",
        obstacles=env.obstacles,
        show_probabilities=False,
        show=False
    )
    visualizer.save_figure(fig, "rl_policy_demo.png")
    print(f"\nPolicy visualization saved to rl_policy_demo.png")


def run_experiment(mode: str = "demo"):
    """Run comprehensive experiment."""
    from experiments.run_experiments import IRLExperiment

    if mode == "full":
        print("Running comprehensive experiment...")
        from experiments.run_experiments import run_comprehensive_experiment
        run_comprehensive_experiment()
    else:
        print("Running demo experiment...")
        from experiments.run_experiments import run_quick_demo
        run_quick_demo()


def list_components():
    """List available project components."""
    print("="*60)
    print("Inverse Reinforcement Learning for Grid-world")
    print("Available Components:")
    print("="*60)

    components = [
        ("Environment", "gridworld_env.py", "Customizable grid world environment"),
        ("Trajectory Generator", "trajectory_generator.py", "Generate expert demonstrations"),
        ("IRL Algorithms", "", "Inverse reinforcement learning methods:"),
        ("  - Linear Programming IRL", "linear_programming_irl.py", "Ng & Russell (2000)"),
        ("  - Maximum Margin IRL", "max_margin_irl.py", "Abbeel & Ng (2004)"),
        ("  - Maximum Entropy IRL", "max_entropy_irl.py", "Ziebart et al. (2008)"),
        ("Preference Learning", "bradley_terry.py", "Bradley-Terry preference model"),
        ("RL Policy Training", "rl_training.py", "Train policies with recovered rewards"),
        ("Experiments", "run_experiments.py", "Comprehensive IRL experiments"),
        ("Visualization", "reward_visualizer.py", "Visualize rewards, policies, trajectories"),
        ("Utilities", "helpers.py", "Helper functions and metrics"),
    ]

    for name, file, description in components:
        print(f"{name:30} {file:25} {description}")

    print("\nUsage examples:")
    print("  python main.py --demo environment")
    print("  python main.py --demo trajectory")
    print("  python main.py --algorithm LPIRL")
    print("  python main.py --experiment full")
    print("  python main.py --test all")


def run_tests():
    """Run all component tests."""
    print("="*60)
    print("Running Component Tests")
    print("="*60)

    # Import numpy for all tests
    import numpy as np

    tests = [
        ("Environment", lambda: exec("from environment.gridworld_env import test_env; test_env()")),
        ("Trajectory Generator", lambda: exec("from data.trajectory_generator import test_trajectory_generator; test_trajectory_generator()")),
        ("LPIRL", lambda: exec("from irl_algorithms.linear_programming_irl import test_lpirl; test_lpirl()")),
        ("MaxEnt IRL", lambda: exec("from irl_algorithms.max_entropy_irl import test_maxent_irl; test_maxent_irl()")),
        ("Bradley-Terry", lambda: exec("from preference.bradley_terry import test_bradley_terry; test_bradley_terry()")),
        ("RL Training", lambda: exec("from policy.rl_training import test_rl_training; test_rl_training()")),
        ("Visualization", lambda: exec("from visualization.reward_visualizer import test_visualizer; test_visualizer()")),
        ("Utilities", lambda: exec("from utils.helpers import test_helpers; test_helpers()")),
    ]

    for test_name, test_func in tests:
        print(f"\nTesting {test_name}...")
        try:
            test_func()
            print(f"✓ {test_name} test passed")
        except Exception as e:
            print(f"✗ {test_name} test failed: {e}")

    print("\n" + "="*60)
    print("All tests completed!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Inverse Reinforcement Learning for Grid-world",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --demo environment        # Run environment demo
  %(prog)s --demo trajectory         # Run trajectory generation demo
  %(prog)s --algorithm LPIRL         # Run LPIRL algorithm demo
  %(prog)s --experiment full         # Run comprehensive experiment
  %(prog)s --test all               # Run all component tests
  %(prog)s --list                   # List available components
        """
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", type=str, choices=["environment", "trajectory", "bradley-terry", "rl-training"],
                      help="Run a specific demo")
    group.add_argument("--algorithm", type=str, choices=["LPIRL", "MMIRL", "MaxEntIRL"],
                      help="Run a specific IRL algorithm demo")
    group.add_argument("--experiment", type=str, choices=["demo", "full"],
                      help="Run experiments (demo or full)")
    group.add_argument("--test", type=str, choices=["all"],
                      help="Run component tests")
    group.add_argument("--list", action="store_true",
                      help="List available components")

    parser.add_argument("--output", type=str, default="output",
                       help="Output directory for results (default: output)")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    if args.list:
        list_components()

    elif args.demo:
        if args.demo == "environment":
            run_environment_demo()
        elif args.demo == "trajectory":
            run_trajectory_demo()
        elif args.demo == "bradley-terry":
            run_bradley_terry_demo()
        elif args.demo == "rl-training":
            run_rl_training_demo()

    elif args.algorithm:
        run_irl_algorithm_demo(args.algorithm)

    elif args.experiment:
        run_experiment(args.experiment)

    elif args.test:
        if args.test == "all":
            run_tests()

    else:
        # No arguments, show help
        parser.print_help()
        print("\nFor a quick start, try:")
        print("  python main.py --demo environment")
        print("  python main.py --demo trajectory")
        print("  python main.py --algorithm LPIRL")


if __name__ == "__main__":
    # Import numpy here since it's used by multiple functions
    import numpy as np

    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user.")
        sys.exit(0)
    except ImportError as e:
        print(f"\nImport error: {e}")
        print("Make sure to install required packages:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)