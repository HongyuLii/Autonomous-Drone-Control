import sys
import os
import time
from datetime import datetime
import argparse
import gymnasium as gym
import numpy as np
import torch
import cv2
import json
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecVideoRecorder,
    VecNormalize,
)

from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
from gym_pybullet_drones.utils.utils import sync, str2bool
from gym_pybullet_drones.utils.enums import ObservationType, ActionType

from scipy.interpolate import interp1d
from FollowTrajectoryAviary import BaseAviaryKnownObstacle


from trajectory_planner.bfs import generate_trajectory
from obstacle import Obstacle
from test_scenarios import DENSE_OBSTACLES

DEFAULT_OBS = ObservationType("kin")  # 'kin' or 'rgb'
DEFAULT_ACT = ActionType("rpm")  # 'rpm' or 'pid' or 'vel' or 'one_d_rpm' or 'one_d_pid'

NUM_WP = 480


# Define start and end of the path (x, y, z)
initial_xyzs = np.array([[0.0, 0.0, 0.1]])
start_pos = np.array([0.0, 0.0, 0.1])
end_pos = np.array([4.0, 4.0, 0.2])  # move 6 meters along x


WAYPOINTS, GRID = generate_trajectory(start_pos, end_pos, NUM_WP, obstacles=DENSE_OBSTACLES[1])
WAYPOINTS = WAYPOINTS[::20]
# print(WAYPOINTS)

parser = argparse.ArgumentParser(description="Single agent reinforcement learning example script")
parser.add_argument(
    "--folder",
    default="",
    type=str,
    help="Folder where the run has saved to",
    metavar="",
)
parser.add_argument(
    "--steps",
    default=1000,
    type=int,
    help="Timesteps to record for",
    metavar="",
)

ARGS = parser.parse_args()

filename = ARGS.folder

video_env = make_vec_env(
    BaseAviaryKnownObstacle,
    env_kwargs=dict(
        waypoints=WAYPOINTS,
        obs=DEFAULT_OBS,
        act=DEFAULT_ACT,
        obstacles=DENSE_OBSTACLES[1],
        load_obs=False,
        grid=GRID,
        gui=True,  # Enable GUI rendering for camera images
    ),
    n_envs=1,
    seed=0,
    vec_env_cls=DummyVecEnv,
)

# Set up video recording
video_env = VecVideoRecorder(
    video_env,
    video_folder=f"{filename}/videos",
    record_video_trigger=lambda step: step % 1e5 == 0,  # record every N timesteps
    video_length=int(1e3),
    name_prefix="ppo_eval",
)

model = PPO.load(filename + "/final_model.zip", env=video_env, device="cpu")  # or "cpu"


frame = video_env.render()
cv2.imwrite(filename + "/video_env.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
obs = video_env.reset()
done = False
max_steps = ARGS.steps
step_count = 0

while not done and step_count < max_steps:
    action, _ = model.predict(obs, deterministic=True)
    obs, _, done, _ = video_env.step(action)

    # print(video_env.get_attr("target_waypoint")[0])  # or current_wp_idx

    # print(done)
    step_count += 1

video_env.close()  # Saves the video

# save rewards curve
import matplotlib.pyplot as plt

try:
    data = np.load(filename + "/evaluations.npz")
    timesteps = data["timesteps"]
    results = data["results"]  # shape = (n_evals, n_eval_episodes)
    mean_rewards = results.mean(axis=1)

    plt.plot(timesteps, mean_rewards)
    plt.xlabel("Timesteps")
    plt.ylabel("Mean Evaluation Reward")
    plt.title("Evaluation Reward Over Time")
    plt.grid(True)
    plt.savefig(filename + "/eval_rewards.png")
except Exception as e:
    print(f"Error: {e}")
