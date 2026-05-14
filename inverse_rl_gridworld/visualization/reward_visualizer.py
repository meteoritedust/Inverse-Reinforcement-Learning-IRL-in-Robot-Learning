"""
Reward and Policy Visualization for Inverse Reinforcement Learning
Visualize reward functions, policies, trajectories, and comparison plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import colors
from typing import List, Tuple, Dict, Any, Optional, Union
import warnings

from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import Trajectory


class RewardVisualizer:
    """
    Visualization tools for IRL results.

    Attributes:
        colormap (str): Colormap for reward visualization
        figsize (Tuple[int, int]): Default figure size
    """

    def __init__(self,
                 colormap: str = "RdYlBu",
                 figsize: Tuple[int, int] = (10, 8)):
        """
        Initialize visualizer.

        Args:
            colormap: Colormap for reward visualization
            figsize: Default figure size
        """
        self.colormap = colormap
        self.figsize = figsize

    def plot_reward_grid(self,
                         reward_grid: np.ndarray,
                         title: str = "Reward Function",
                         obstacles: Optional[List[Tuple[int, int]]] = None,
                         terminal_states: Optional[Dict[Tuple[int, int], float]] = None,
                         start_state: Optional[Tuple[int, int]] = None,
                         show_values: bool = True,
                         show_colorbar: bool = True,
                         show: bool = True) -> plt.Figure:
        """
        Plot reward function as a heatmap.

        Args:
            reward_grid: Reward grid to visualize
            title: Plot title
            obstacles: List of obstacle positions
            terminal_states: Terminal states with rewards
            start_state: Start state position
            show_values: Whether to show reward values in cells
            show_colorbar: Whether to show colorbar
            show: Whether to display the plot

        Returns:
            Matplotlib figure
        """
        rows, cols = reward_grid.shape

        fig, ax = plt.subplots(figsize=self.figsize)

        # Create heatmap
        im = ax.imshow(reward_grid, cmap=self.colormap,
                       aspect='auto', origin='upper')

        # Add grid lines
        ax.set_xticks(np.arange(cols))
        ax.set_yticks(np.arange(rows))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(which='both', color='black', linestyle='-', linewidth=0.5)

        # Add text annotations
        if show_values:
            for i in range(rows):
                for j in range(cols):
                    value = reward_grid[i, j]
                    # Format based on magnitude
                    if abs(value) < 0.01:
                        text = "0"
                    elif abs(value) < 0.1:
                        text = f"{value:.2f}"
                    else:
                        text = f"{value:.1f}"

                    color = 'black' if abs(value) < np.max(np.abs(reward_grid)) * 0.7 else 'white'
                    ax.text(j, i, text, ha='center', va='center',
                           color=color, fontsize=9)

        # Mark obstacles
        if obstacles:
            for (r, c) in obstacles:
                rect = patches.Rectangle((c-0.5, r-0.5), 1, 1,
                                        linewidth=2, edgecolor='black',
                                        facecolor='gray', alpha=0.7)
                ax.add_patch(rect)
                ax.text(c, r, 'X', ha='center', va='center',
                       color='white', fontsize=12, fontweight='bold')

        # Mark terminal states
        if terminal_states:
            for (r, c), reward in terminal_states.items():
                color = 'green' if reward > 0 else 'red' if reward < 0 else 'yellow'
                rect = patches.Rectangle((c-0.5, r-0.5), 1, 1,
                                        linewidth=3, edgecolor=color,
                                        facecolor='none', alpha=0.8)
                ax.add_patch(rect)
                symbol = '+' if reward > 0 else '-' if reward < 0 else 'T'
                ax.text(c, r, symbol, ha='center', va='center',
                       color=color, fontsize=12, fontweight='bold')

        # Mark start state
        if start_state:
            r, c = start_state
            circle = patches.Circle((c, r), radius=0.3,
                                   linewidth=2, edgecolor='blue',
                                   facecolor='lightblue', alpha=0.8)
            ax.add_patch(circle)
            ax.text(c, r, 'S', ha='center', va='center',
                   color='blue', fontsize=10, fontweight='bold')

        # Add colorbar
        if show_colorbar:
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('Reward Value', rotation=270, labelpad=15)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)

        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def plot_policy(self,
                    policy: Dict[Tuple[int, int], Dict[Action, float]],
                    grid_size: Tuple[int, int],
                    title: str = "Policy Visualization",
                    obstacles: Optional[List[Tuple[int, int]]] = None,
                    show_probabilities: bool = False,
                    show: bool = True) -> plt.Figure:
        """
        Plot policy as arrows.

        Args:
            policy: Policy mapping states to action probabilities
            grid_size: Size of the grid
            title: Plot title
            obstacles: List of obstacle positions
            show_probabilities: Whether to show probability values
            show: Whether to display the plot

        Returns:
            Matplotlib figure
        """
        rows, cols = grid_size

        fig, ax = plt.subplots(figsize=self.figsize)

        # Create empty grid
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(-0.5, rows - 0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # So (0,0) is top-left

        # Draw grid
        for i in range(rows):
            for j in range(cols):
                rect = patches.Rectangle((j-0.5, i-0.5), 1, 1,
                                        linewidth=1, edgecolor='gray',
                                        facecolor='white', alpha=0.3)
                ax.add_patch(rect)

        # Mark obstacles
        if obstacles:
            for (r, c) in obstacles:
                rect = patches.Rectangle((c-0.5, r-0.5), 1, 1,
                                        linewidth=2, edgecolor='black',
                                        facecolor='gray', alpha=0.7)
                ax.add_patch(rect)
                ax.text(c, r, 'X', ha='center', va='center',
                       color='white', fontsize=12, fontweight='bold')

        # Draw policy arrows
        arrow_scale = 0.3
        for (r, c), action_probs in policy.items():
            # Skip obstacles
            if obstacles and (r, c) in obstacles:
                continue

            # Draw arrows for each action with probability > threshold
            for action, prob in action_probs.items():
                if prob > 0.05:  # Only show actions with >5% probability
                    # Arrow direction
                    if action == Action.UP:
                        dx, dy = 0, -arrow_scale
                    elif action == Action.DOWN:
                        dx, dy = 0, arrow_scale
                    elif action == Action.LEFT:
                        dx, dy = -arrow_scale, 0
                    elif action == Action.RIGHT:
                        dx, dy = arrow_scale, 0
                    else:
                        continue

                    # Arrow color based on probability
                    color = plt.cm.Blues(prob * 0.8 + 0.2)
                    alpha = 0.3 + prob * 0.7

                    # Draw arrow
                    ax.arrow(c, r, dx, dy,
                            head_width=0.1, head_length=0.1,
                            fc=color, ec=color, alpha=alpha,
                            linewidth=1.5 + prob * 2)

                    # Add probability text
                    if show_probabilities and prob > 0.1:
                        # Offset text based on direction
                        if action == Action.UP:
                            tx, ty = c, r - 0.2
                        elif action == Action.DOWN:
                            tx, ty = c, r + 0.2
                        elif action == Action.LEFT:
                            tx, ty = c - 0.2, r
                        elif action == Action.RIGHT:
                            tx, ty = c + 0.2, r

                        ax.text(tx, ty, f'{prob:.2f}',
                               ha='center', va='center',
                               fontsize=7, color=color,
                               alpha=0.8)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)
        ax.set_xticks(range(cols))
        ax.set_yticks(range(rows))
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def plot_trajectory(self,
                        trajectory: Trajectory,
                        grid_size: Tuple[int, int],
                        title: str = "Trajectory Visualization",
                        obstacles: Optional[List[Tuple[int, int]]] = None,
                        start_state: Optional[Tuple[int, int]] = None,
                        show_steps: bool = True,
                        show: bool = True) -> plt.Figure:
        """
        Plot a trajectory through the grid.

        Args:
            trajectory: Trajectory to visualize
            grid_size: Size of the grid
            title: Plot title
            obstacles: List of obstacle positions
            start_state: Start state (if different from trajectory start)
            show_steps: Whether to show step numbers
            show: Whether to display the plot

        Returns:
            Matplotlib figure
        """
        rows, cols = grid_size

        fig, ax = plt.subplots(figsize=self.figsize)

        # Create empty grid
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(-0.5, rows - 0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # So (0,0) is top-left

        # Draw grid
        for i in range(rows):
            for j in range(cols):
                rect = patches.Rectangle((j-0.5, i-0.5), 1, 1,
                                        linewidth=1, edgecolor='gray',
                                        facecolor='white', alpha=0.3)
                ax.add_patch(rect)

        # Mark obstacles
        if obstacles:
            for (r, c) in obstacles:
                rect = patches.Rectangle((c-0.5, r-0.5), 1, 1,
                                        linewidth=2, edgecolor='black',
                                        facecolor='gray', alpha=0.7)
                ax.add_patch(rect)
                ax.text(c, r, 'X', ha='center', va='center',
                       color='white', fontsize=12, fontweight='bold')

        # Plot trajectory
        states = trajectory.states
        if not states:
            warnings.warn("Trajectory has no states to plot")
            return fig

        # Convert states to (x, y) coordinates
        x_coords = [c for (r, c) in states]
        y_coords = [r for (r, c) in states]

        # Plot path
        ax.plot(x_coords, y_coords, 'o-', linewidth=2, markersize=8,
                color='blue', alpha=0.7, markerfacecolor='lightblue',
                markeredgecolor='blue', markeredgewidth=2)

        # Mark start and end
        start_r, start_c = states[0]
        ax.plot(start_c, start_r, 'o', markersize=12,
                color='green', markerfacecolor='lightgreen',
                markeredgecolor='green', markeredgewidth=2)
        ax.text(start_c, start_r, 'Start', ha='center', va='bottom',
               fontsize=10, fontweight='bold', color='green')

        end_r, end_c = states[-1]
        ax.plot(end_c, end_r, 's', markersize=12,
                color='red', markerfacecolor='lightcoral',
                markeredgecolor='red', markeredgewidth=2)
        ax.text(end_c, end_r, 'End', ha='center', va='top',
               fontsize=10, fontweight='bold', color='red')

        # Add step numbers
        if show_steps and len(states) <= 50:  # Don't show if too many steps
            for step, (r, c) in enumerate(states):
                ax.text(c, r, str(step), ha='center', va='center',
                       fontsize=7, color='black', alpha=0.7)

        # Mark start state if provided (different from trajectory start)
        if start_state and start_state != states[0]:
            sr, sc = start_state
            ax.plot(sc, sr, '*', markersize=15,
                   color='orange', markerfacecolor='yellow',
                   markeredgecolor='orange', markeredgewidth=2)
            ax.text(sc, sr, 'S', ha='center', va='center',
                   fontsize=10, fontweight='bold', color='orange')

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)
        ax.set_xticks(range(cols))
        ax.set_yticks(range(rows))
        ax.grid(True, alpha=0.3)

        # Add trajectory info
        info_text = (f"Length: {len(states)} steps\n"
                    f"Total Reward: {trajectory.get_total_reward():.3f}")
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def plot_reward_comparison(self,
                               true_reward: np.ndarray,
                               learned_rewards: Dict[str, np.ndarray],
                               title: str = "Reward Function Comparison",
                               show: bool = True) -> plt.Figure:
        """
        Compare true reward with learned rewards.

        Args:
            true_reward: True reward function
            learned_rewards: Dictionary of algorithm names to learned rewards
            title: Plot title
            show: Whether to display the plot

        Returns:
            Matplotlib figure
        """
        n_algorithms = len(learned_rewards)
        n_plots = n_algorithms + 1  # +1 for true reward

        # Determine grid layout
        n_cols = min(3, n_plots)
        n_rows = (n_plots + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols,
                                figsize=(5*n_cols, 4*n_rows))

        if n_plots == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        # Plot true reward
        ax = axes[0]
        im_true = ax.imshow(true_reward, cmap=self.colormap, aspect='auto')
        ax.set_title("True Reward", fontsize=12, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im_true, ax=ax, fraction=0.046, pad=0.04)

        # Plot learned rewards
        for idx, (alg_name, learned_reward) in enumerate(learned_rewards.items(), 1):
            if idx >= len(axes):
                break

            ax = axes[idx]

            # Ensure shapes match
            if learned_reward.shape != true_reward.shape:
                if learned_reward.size == true_reward.size:
                    learned_reward = learned_reward.reshape(true_reward.shape)
                else:
                    warnings.warn(f"Shape mismatch for {alg_name}: "
                                 f"{learned_reward.shape} vs {true_reward.shape}")
                    continue

            im = ax.imshow(learned_reward, cmap=self.colormap, aspect='auto')

            # Compute correlation
            correlation = np.corrcoef(true_reward.flatten(),
                                     learned_reward.flatten())[0, 1]
            if np.isnan(correlation):
                correlation = 0.0

            ax.set_title(f"{alg_name}\nCorrelation: {correlation:.3f}",
                        fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Hide unused subplots
        for idx in range(n_plots, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def plot_learning_curve(self,
                            loss_history: List[float],
                            title: str = "Learning Curve",
                            xlabel: str = "Iteration",
                            ylabel: str = "Loss",
                            show: bool = True) -> plt.Figure:
        """
        Plot learning curve.

        Args:
            loss_history: List of loss values over iterations
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            show: Whether to display the plot

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        iterations = range(len(loss_history))

        ax.plot(iterations, loss_history, 'b-', linewidth=2)
        ax.fill_between(iterations, 0, loss_history, alpha=0.3)

        # Add moving average
        if len(loss_history) > 10:
            window = max(1, len(loss_history) // 20)
            moving_avg = np.convolve(loss_history, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(loss_history)), moving_avg,
                   'r--', linewidth=1.5, alpha=0.7, label=f'Moving Avg (window={window})')
            ax.legend()

        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Log scale if values span large range
        if max(loss_history) > 10 * min(loss_history) and min(loss_history) > 0:
            ax.set_yscale('log')

        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def save_figure(self, fig: plt.Figure, filename: str, dpi: int = 150) -> None:
        """
        Save figure to file.

        Args:
            fig: Matplotlib figure
            filename: Output filename
            dpi: Resolution
        """
        fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        print(f"Figure saved to {filename}")


def test_visualizer():
    """Test visualization functions."""
    from environment.gridworld_env import create_default_gridworld
    from data.trajectory_generator import TrajectoryGenerator
    from policy.rl_training import RLPolicyTrainer

    print("Testing Reward Visualizer")
    print("=" * 50)

    # Create environment
    env = create_default_gridworld()
    print(f"Environment: {env.grid_size} grid")

    # Create visualizer
    visualizer = RewardVisualizer()

    # 1. Plot true reward
    print("\n1. Plotting true reward...")
    true_reward = np.zeros(env.grid_size)
    true_reward[4, 4] = 1.0
    true_reward[2, 3] = 0.5

    fig1 = visualizer.plot_reward_grid(
        true_reward,
        title="True Reward Function",
        obstacles=env.obstacles,
        terminal_states=env.terminal_states,
        start_state=env.start_state,
        show=False
    )

    # 2. Generate and plot a trajectory
    print("2. Plotting example trajectory...")
    generator = TrajectoryGenerator(env, max_steps=20)
    trajectory = generator.generate_trajectory()

    fig2 = visualizer.plot_trajectory(
        trajectory,
        env.grid_size,
        title="Example Trajectory",
        obstacles=env.obstacles,
        show_steps=True,
        show=False
    )

    # 3. Plot policy
    print("3. Plotting example policy...")
    trainer = RLPolicyTrainer(env)
    policy = trainer.value_iteration(true_reward)

    fig3 = visualizer.plot_policy(
        policy,
        env.grid_size,
        title="Optimal Policy",
        obstacles=env.obstacles,
        show_probabilities=False,
        show=False
    )

    # 4. Plot reward comparison
    print("4. Plotting reward comparison...")
    # Create some dummy learned rewards
    learned_rewards = {
        "LPIRL": true_reward * 0.8 + np.random.normal(0, 0.1, true_reward.shape),
        "MaxEntIRL": true_reward * 0.9 + np.random.normal(0, 0.05, true_reward.shape),
        "MMIRL": true_reward * 0.7 + np.random.normal(0, 0.15, true_reward.shape)
    }

    fig4 = visualizer.plot_reward_comparison(
        true_reward,
        learned_rewards,
        title="Reward Function Comparison",
        show=False
    )

    # 5. Plot learning curve
    print("5. Plotting learning curve...")
    # Create dummy loss history
    loss_history = np.exp(-np.linspace(0, 5, 100)) + np.random.normal(0, 0.05, 100)
    loss_history = np.maximum(loss_history, 0.01)

    fig5 = visualizer.plot_learning_curve(
        loss_history,
        title="Example Learning Curve",
        show=False
    )

    # Save figures
    print("\nSaving test figures...")
    visualizer.save_figure(fig1, "test_true_reward.png")
    visualizer.save_figure(fig2, "test_trajectory.png")
    visualizer.save_figure(fig3, "test_policy.png")
    visualizer.save_figure(fig4, "test_reward_comparison.png")
    visualizer.save_figure(fig5, "test_learning_curve.png")

    print("\nVisualization tests completed!")
    print("Check the current directory for PNG files.")

    # Close figures to free memory
    plt.close('all')


if __name__ == "__main__":
    test_visualizer()