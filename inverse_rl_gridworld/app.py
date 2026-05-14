import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
import os
import time

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment.gridworld_env import GridWorldEnv, Action
from data.trajectory_generator import TrajectoryGenerator
from preference.bradley_terry import BradleyTerryModel, PreferencePair
from visualization.reward_visualizer import RewardVisualizer
from policy.rl_training import RLPolicyTrainer

# Set page config
st.set_page_config(page_title="IRL GridWorld Interactive Dashboard", layout="wide")

st.title("🎮 Inverse RL GridWorld Interactive Dashboard")
st.markdown("""
This dashboard allows you to interactively explore Inverse Reinforcement Learning algorithms. 
You can visualize the **Reward Landscape** in 3D and compare **Active Learning** efficiency against the random baseline.
""")


def has_path(size, obstacles, start=(0, 0), goal=None):
    rows, cols = size
    if goal is None:
        goal = (rows - 1, cols - 1)
    blocked = set(obstacles)
    if start in blocked or goal in blocked:
        return False
    queue = [start]
    visited = {start}
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while queue:
        r, c = queue.pop(0)
        if (r, c) == goal:
            return True
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            ns = (nr, nc)
            if 0 <= nr < rows and 0 <= nc < cols and ns not in blocked and ns not in visited:
                visited.add(ns)
                queue.append(ns)
    return False


def generate_obstacles(size):
    rows, cols = size
    obstacles = []
    wall_col = cols // 2
    for r in range(rows):
        if r != rows // 2:
            obstacles.append((r, wall_col))
    np.random.seed(42)
    for _ in range(int(rows * cols * 0.08)):
        r, c = np.random.randint(0, rows), np.random.randint(0, cols)
        if (r, c) not in obstacles and (r, c) != (0, 0) and (r, c) != (rows - 1, cols - 1):
            obstacles.append((r, c))
    removable = [obs for obs in obstacles if obs[1] != wall_col]
    while not has_path(size, obstacles) and removable:
        obstacles.remove(removable.pop())
    if not has_path(size, obstacles):
        obstacles = [obs for obs in obstacles if obs[1] == wall_col]
    return sorted(obstacles)


def safe_corr(a, b):
    corr = np.corrcoef(a, b)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(corr)


def select_non_blocking_action(state, action_probs, env, prev_state=None, visit_counts=None):
    """Select best action avoiding revisits and backtracking."""
    ranked_actions = sorted(action_probs.items(), key=lambda x: x[1], reverse=True)
    candidates = []
    for action, prob in ranked_actions:
        dr, dc = env.action_map[action]
        nr, nc = state[0] + dr, state[1] + dc
        ns = (nr, nc)
        if 0 <= nr < env.rows and 0 <= nc < env.cols and ns not in env.obstacles:
            if ns != state:
                revisit_penalty = 0.0
                if visit_counts is not None:
                    visits = visit_counts.get(ns, 0)
                    # Exponentially increasing penalty for revisits
                    revisit_penalty = 0.3 * (visits ** 1.5)
                backtrack_penalty = 0.0
                if prev_state is not None and ns == prev_state:
                    backtrack_penalty = 0.5
                score = prob - revisit_penalty - backtrack_penalty
                candidates.append((score, action, ns))
    if candidates:
        # Prefer unvisited cells strongly
        unvisited = [c for c in candidates if visit_counts and visit_counts.get(c[2], 0) == 0]
        if unvisited:
            unvisited.sort(key=lambda x: x[0], reverse=True)
            return unvisited[0][1]
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    return ranked_actions[0][0]

# --- Sidebar Controls ---
st.sidebar.header("🔧 Environment Configuration")
grid_size_val = st.sidebar.slider("Grid Size", 5, 15, 10)
grid_size = (grid_size_val, grid_size_val)

# Initialize obstacles in session state
if 'obstacles' not in st.session_state or st.session_state.get('last_grid_size') != grid_size_val:
    st.session_state.obstacles = generate_obstacles(grid_size)
    st.session_state.last_grid_size = grid_size_val

# Obstacle Removal UI
st.sidebar.subheader("🚧 Manage Obstacles")
obstacle_options = [f"({r}, {c})" for r, c in st.session_state.obstacles]
to_remove = st.sidebar.multiselect("Select obstacles to REMOVE:", options=obstacle_options)

if st.sidebar.button("Remove Selected Obstacles"):
    new_obstacles = []
    for obs in st.session_state.obstacles:
        if f"({obs[0]}, {obs[1]})" not in to_remove:
            new_obstacles.append(obs)
    st.session_state.obstacles = new_obstacles
    st.rerun()

if st.sidebar.button("Reset Obstacles"):
    if 'last_grid_size' in st.session_state:
        del st.session_state.last_grid_size
    st.rerun()

st.sidebar.header("🤖 Bradley-Terry Active Learning")
n_queries_total = st.sidebar.number_input("Total Queries", 50, 500, 200, step=50)
batch_size = st.sidebar.number_input("Batch Size", 10, 100, 40, step=10)
n_iterations = st.sidebar.number_input("Training Iterations", 10, 200, 50, step=10)
collision_penalty = st.sidebar.slider("Collision Penalty", -1.0, 0.0, -0.2, 0.05)

st.sidebar.header("🚶 Navigation Settings")
max_nav_steps = st.sidebar.slider("Max Navigation Steps",
                                   min_value=grid_size_val * 2,
                                   max_value=grid_size_val * grid_size_val * 4,
                                   value=grid_size_val * grid_size_val * 2,
                                   step=grid_size_val,
                                   help="Maximum steps the robot can take to reach the goal")

# --- Initialize Environment ---
@st.cache_resource
def get_env(size, obstacle_tuple, collision_penalty_value):
    obstacles = list(obstacle_tuple)
    rows, cols = size
            
    terminal_states = {(rows-1, cols-1): 1.0}
    reward_grid = np.full(size, -0.01)
    
    env = GridWorldEnv(
        grid_size=size,
        obstacles=obstacles,
        terminal_states=terminal_states,
        start_state=(0, 0),
        reward_grid=reward_grid,
        noise=0.05,
        collision_penalty=collision_penalty_value
    )
    return env

env = get_env(grid_size, tuple(st.session_state.obstacles), collision_penalty)

# --- Layout ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📍 2D Grid Environment")
    # Custom 2D Grid using Plotly
    grid_display = np.zeros(grid_size)
    for r, c in env.obstacles:
        grid_display[r, c] = -1 # Obstacles
    r_goal, c_goal = list(env.terminal_states.keys())[0]
    grid_display[r_goal, c_goal] = 1 # Goal
    
    fig_2d = px.imshow(grid_display, 
                       labels=dict(x="Column", y="Row", color="Type"),
                       color_continuous_scale=['#808080', '#F5F5F5', '#00FF00'], # Gray, White, Green
                       title="Grid Layout (Gray: Obstacle, Green: Goal)")
    st.plotly_chart(fig_2d, use_container_width=True)

with col2:
    st.subheader("⛰️ 3D Reward Landscape (Ground Truth)")
    true_reward = np.zeros(grid_size)
    true_reward[r_goal, c_goal] = 1.0
    
    fig_3d = go.Figure(data=[go.Surface(z=true_reward, colorscale='RdYlBu')])
    fig_3d.update_layout(scene=dict(zaxis_title='Reward'), title="True Reward Surface")
    st.plotly_chart(fig_3d, use_container_width=True)

# --- Active Learning Simulation ---
st.divider()
st.subheader("🚀 Active Learning vs. Random Baseline")

# Initialize session state for persistence
if 'simulation_done' not in st.session_state:
    st.session_state.simulation_done = False
if 'learned_r_grid' not in st.session_state:
    st.session_state.learned_r_grid = None
if 'active_correlations' not in st.session_state:
    st.session_state.active_correlations = []
if 'random_correlations' not in st.session_state:
    st.session_state.random_correlations = []
if 'queries_history' not in st.session_state:
    st.session_state.queries_history = []

if st.button("Run Simulation (Comparing Sample Efficiency)"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Setup
    generator = TrajectoryGenerator(env, max_steps=grid_size[0] * 6)
    true_reward_grid = np.zeros(grid_size)
    max_dist = (grid_size[0] - 1) + (grid_size[1] - 1)
    for r in range(grid_size[0]):
        for c in range(grid_size[1]):
            dist = abs(r - r_goal) + abs(c - c_goal)
            true_reward_grid[r, c] = -dist / max_dist
    true_reward_grid[r_goal, c_goal] = 1.0
    random_trajectories = generator.generate_trajectories(220)
    expert_trajectories = generator.generate_expert_trajectories(
        n_trajectories=120,
        expert_reward=true_reward_grid,
        temperature=0.3,
        discount=0.95
    )
    trajectories = random_trajectories + expert_trajectories
    feature_dim = grid_size[0] * grid_size[1]
    true_weights = true_reward_grid.flatten()
    
    st.session_state.random_correlations = []
    st.session_state.active_correlations = []
    st.session_state.queries_history = []
    
    # 1. Random Baseline
    random_model = BradleyTerryModel(feature_dim=feature_dim, learning_rate=0.01, n_iterations=n_iterations * 3, regularization=0.001)
    all_random_prefs = random_model.generate_synthetic_preferences(trajectories, true_weights, n_queries_total, noise=0.02)
    
    # 2. Active Model
    active_model = BradleyTerryModel(feature_dim=feature_dim, learning_rate=0.01, n_iterations=n_iterations * 3, regularization=0.001)
    active_prefs = []
    seen_pairs = set()
    
    # Simulation Loop
    for idx, i in enumerate(range(0, n_queries_total, batch_size)):
        current_n = min(batch_size, n_queries_total - i)
        # Update progress
        progress = min((i + current_n) / n_queries_total, 1.0)
        progress_bar.progress(progress)
        status_text.text(f"Training batch {idx+1}... ({min(i+current_n, n_queries_total)} queries)")
        
        # --- Random Step ---
        current_random_prefs = all_random_prefs[:i+current_n]
        random_weights = BradleyTerryModel(feature_dim=feature_dim, learning_rate=0.01, n_iterations=n_iterations * 3, regularization=0.001).fit(current_random_prefs)
        st.session_state.random_correlations.append(safe_corr(true_weights, random_weights))
        
        # --- Active Step ---
        # Evaluate more candidates to find better active pairs
        selected_pairs = active_model.select_queries_actively(trajectories, n_queries=current_n, n_candidates=1000)
        # Generate labels for active
        temp_model = BradleyTerryModel(feature_dim=feature_dim)
        temp_model.reward_weights = true_weights
        for ia, ib in selected_pairs:
            pair_key = (min(ia, ib), max(ia, ib))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            true_prob = temp_model.compute_preference_probability(trajectories[ia], trajectories[ib])
            pref = 0 if true_prob > 0.5 else 1
            if np.random.random() < 0.02:
                pref = 1 - pref
            active_prefs.append(PreferencePair(trajectories[ia], trajectories[ib], pref))
        
        active_weights = BradleyTerryModel(feature_dim=feature_dim, learning_rate=0.01, n_iterations=n_iterations * 3, regularization=0.001).fit(active_prefs)
        active_model.reward_weights = active_weights
        st.session_state.active_correlations.append(safe_corr(true_weights, active_weights))
        st.session_state.queries_history.append(i + current_n)

    st.session_state.learned_r_grid = active_weights.reshape(grid_size)
    st.session_state.simulation_done = True
    st.success(f"Simulation Complete! Active Learning improvement: {st.session_state.active_correlations[-1] - st.session_state.random_correlations[-1]:.4f}")

# --- Display Results and Animation (Outside the button block) ---
if st.session_state.simulation_done:
    res_col1, res_col2 = st.columns(2)
    
    with res_col1:
        st.write("📊 Learning Curve")
        fig_lc = go.Figure()
        fig_lc.add_trace(go.Scatter(x=st.session_state.queries_history, y=st.session_state.random_correlations, name="Random (Baseline)", mode='lines+markers'))
        fig_lc.add_trace(go.Scatter(x=st.session_state.queries_history, y=st.session_state.active_correlations, name="Active (Proposed)", mode='lines+markers'))
        fig_lc.update_layout(xaxis_title="Queries", yaxis_title="Reward Correlation")
        st.plotly_chart(fig_lc, use_container_width=True)
        
    with res_col2:
        st.write("⛰️ Learned Reward (Active)")
        fig_learned_3d = go.Figure(data=[go.Surface(z=st.session_state.learned_r_grid, colorscale='RdYlBu')])
        fig_learned_3d.update_layout(title="Learned 3D Reward Surface")
        st.plotly_chart(fig_learned_3d, use_container_width=True)

    # --- Policy Training and Robot Animation ---
    st.divider()
    st.subheader("🤖 Robot Policy Deployment & Animation")
    st.markdown("Now, we use the **Learned Reward** to train an optimal policy via **Value Iteration**. Watch the robot navigate the grid!")
    
    # 1. Train Policy using Value Iteration
    deploy_reward = st.session_state.learned_r_grid.copy()
    deploy_reward[r_goal, c_goal] = max(1.0, float(np.max(deploy_reward)))
    nav_env = GridWorldEnv(
        grid_size=env.grid_size,
        obstacles=env.obstacles,
        terminal_states=env.terminal_states,
        start_state=env.start_state,
        reward_grid=env.reward_grid.copy(),
        noise=0.0,
        collision_penalty=collision_penalty
    )
    trainer = RLPolicyTrainer(nav_env, discount=0.9)
    policy = trainer.value_iteration(deploy_reward)
    
    # 2. Setup Animation
    anim_placeholder = st.empty()
    status_msg = st.empty()
    
    if st.button("Start Robot Navigation"):
        current_state = nav_env.reset()
        prev_state = None
        done = False
        steps = 0
        path = [current_state]
        visit_counts = {current_state: 1}
        # max_nav_steps is set from the sidebar slider
        
        while not done and steps < max_nav_steps:
            # Display current grid state
            display_grid = np.zeros(grid_size)
            for r, c in nav_env.obstacles:
                display_grid[r, c] = -1  # Obstacle
            r_goal, c_goal = list(nav_env.terminal_states.keys())[0]
            display_grid[r_goal, c_goal] = 2  # Goal
            
            # Draw robot path
            for pr, pc in path[:-1]:
                display_grid[pr, pc] = 0.5  # Path
            
            # Robot's current position
            display_grid[current_state[0], current_state[1]] = 1.0  # Robot
            
            # Plotly Heatmap
            fig_anim = px.imshow(display_grid,
                               labels=dict(x="Column", y="Row", color="Value"),
                               color_continuous_scale=['#808080', '#F5F5F5', '#ADD8E6', '#0000FF', '#00FF00'], 
                               zmin=-1, zmax=2,
                               title=f"Robot Step: {steps}")
            
            fig_anim.update_layout(coloraxis_showscale=False)
            anim_placeholder.plotly_chart(fig_anim, use_container_width=True)
            
            # Get action from policy
            action_probs = policy[current_state]
            action = select_non_blocking_action(
                current_state,
                action_probs,
                nav_env,
                prev_state=prev_state,
                visit_counts=visit_counts
            )
            
            # Step in environment
            next_state, reward, done, info = nav_env.step(action)
            
            if info.get("hit_boundary"):
                status_msg.warning(f"Step {steps}: 碰撞障碍物/边界，位置保持在 {current_state}")
            elif info.get("state_changed"):
                status_msg.info(f"Step {steps}: 成功移动 {current_state} -> {next_state}")
            else:
                status_msg.info(f"Step {steps}: 原地未移动，当前位置 {current_state}")
            
            prev_state = current_state
            current_state = next_state
            visit_counts[current_state] = visit_counts.get(current_state, 0) + 1
            path.append(current_state)
            steps += 1
            time.sleep(0.3)
            
        if done:
            status_msg.success(f"Goal Reached in {steps} steps! 🎉")
        else:
            status_msg.error("Failed to reach goal within step limit.")

st.divider()
st.info("💡 Tip: Try changing the 'Grid Size' or 'Total Queries' in the sidebar to see how the active learning efficiency scales!")
