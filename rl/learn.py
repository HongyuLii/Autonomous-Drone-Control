"""Script demonstrating the use of `gym_pybullet_drones`'s Gymnasium interface.

Classes HoverAviary and MultiHoverAviary are used as learning envs for the PPO algorithm.

Example
-------
In a terminal, run as:

    $ python learn.py --multiagent false
    $ python learn.py --multiagent true

Notes
-----
This is a minimal working example integrating `gym-pybullet-drones` with
reinforcement learning library `stable-baselines3`.

"""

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
import random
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

np.set_printoptions(threshold=sys.maxsize)

DEFAULT_GUI = True
DEFAULT_RECORD_VIDEO = False
DEFAULT_OUTPUT_FOLDER = "results"
DEFAULT_COLAB = False

DEFAULT_OBS = ObservationType("kin")  # 'kin' or 'rgb'
DEFAULT_ACT = ActionType("pid")  # 'rpm' or 'pid' or 'vel' or 'one_d_rpm' or 'one_d_pid'
DEFAULT_AGENTS = 2
DEFAULT_MA = False


"""Set up waypoints"""

#### Initialize a bfs trajectory ######################
NUM_WP = 50

# Define start and end of the path (x, y, z)
initial_xyzs = np.array([[0.0, 0.0, 0.2]])
start_pos = np.array([0.0, 0.0, 0.2])
end_pos = np.array([4.0, 4.0, 0.2])  # move 6 meters along x
end_pos_train_2 = np.array([3.0, 4.0, 0.2])
end_pos_eval = np.array([4.0, 3.0, 0.2])

WAYPOINTS, GRID = generate_trajectory(start_pos, end_pos, NUM_WP, obstacles=DENSE_OBSTACLES[2])
WAYPOINTS_TRAIN_2, _ = generate_trajectory(start_pos, end_pos_train_2, NUM_WP, obstacles=DENSE_OBSTACLES[2])
# WAYPOINTS = WAYPOINTS[::20]
eval_WAYPOINTS, _ = generate_trajectory(start_pos, end_pos_eval, NUM_WP, obstacles=DENSE_OBSTACLES[2])


policy_kwargs = dict(
    net_arch=dict(pi=[256, 256], vf=[256, 256]),
    ortho_init=True,
)

training_args = dict(
    batch_size=4096,  # factor of n_envs + n_steps according to warning
    n_steps=4096,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=policy_kwargs,
    device="cuda",
    verbose=1,
)

target_reward = 12000

# index_pool = list(range(32))
# random.shuffle(index_pool)  # Optional: to randomize order

def make_env(index):
    #index = index_pool.pop()  # Assign a unique index
    def _init():
        waypoints = WAYPOINTS if index < 16 else WAYPOINTS_TRAIN_2
        return BaseAviaryKnownObstacle(
            waypoints=waypoints,
            initial_xyzs=initial_xyzs,
            obs=DEFAULT_OBS,
            act=DEFAULT_ACT,
            obstacles=DENSE_OBSTACLES[1],
            load_obs=False,
            grid=GRID,
        )
    return _init

def run(output_folder=DEFAULT_OUTPUT_FOLDER):

    N_ENVS = 32
    total_steps = 8e6

    timestamp = datetime.now().strftime("%m.%d.%Y_%H.%M.%S")
    filename = os.path.join(output_folder, "PPO-" + timestamp)
    os.makedirs(filename + "/", exist_ok=True)

    with open(f"{filename}/metadata.txt", "w") as f:
        f.write(
            f"Number of parallel envs: {N_ENVS}\nsteps: {total_steps:.0e}\ntarget reward: {target_reward:.0e}"
        )
        json.dump(policy_kwargs, f, ensure_ascii=False)
        json.dump(training_args, f, ensure_ascii=False)
        f.write(f"\ninitial: {initial_xyzs}\nWaypoints: {WAYPOINTS}")

    """Set up training and eval envs"""

    # Create VecEnv
    #train_env = make_vec_env(make_env, n_envs=N_ENVS, seed=0, vec_env_cls=SubprocVecEnv)

    # Create VecEnv
    # env_fns = [make_env(i) for i in range(N_ENVS)]
    # train_env = SubprocVecEnv(env_fns)

    train_env = make_vec_env(
        BaseAviaryKnownObstacle,
        env_kwargs=dict(
            waypoints=WAYPOINTS_TRAIN_2,
            initial_xyzs=initial_xyzs,
            obs=DEFAULT_OBS,
            act=DEFAULT_ACT,
            obstacles=DENSE_OBSTACLES[2],
            load_obs=False,
            grid=GRID,
        ),
        n_envs=N_ENVS,
        seed=0,
        vec_env_cls=SubprocVecEnv,
    )

    # train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    eval_env = make_vec_env(
        BaseAviaryKnownObstacle,
        env_kwargs=dict(
            waypoints=eval_WAYPOINTS,
            obs=DEFAULT_OBS,
            act=DEFAULT_ACT,
            obstacles=DENSE_OBSTACLES[2],
            load_obs=False,
            grid=GRID,
            # user_debug_gui=False,
            # gui=True,
        ),
        n_envs=1,
        seed=0,
        vec_env_cls=DummyVecEnv,
    )

    #### Check the environment's spaces ########################
    print("[INFO] Action space:", train_env.action_space)
    print("[INFO] Observation space:", train_env.observation_space)

    #### Train the model #######################################

    model = PPO(  # use a2c instead of ppo
        "MlpPolicy",
        train_env,
        batch_size=4096,  # factor of n_envs + n_steps according to warning
        n_steps=4096,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        device="cuda",
        verbose=1,
    )

    #### Target cumulative rewards (problem-dependent) ##########
    callback_on_best = StopTrainingOnRewardThreshold(reward_threshold=target_reward, verbose=1)
    eval_callback = EvalCallback(
        eval_env,
        callback_on_new_best=callback_on_best,
        verbose=1,
        best_model_save_path=filename + "/",
        log_path=filename + "/",  # evaluations.npz
        eval_freq=int(1e5),
        deterministic=True,
        render=False,
    )
    model.learn(
        total_timesteps=total_steps,
        callback=eval_callback,
        log_interval=1,
    )

    # cleanup
    eval_env.close()
    train_env.close()

    model.save(filename + "/final_model.zip")
    print(filename)

    # ############################################################################
    # # Record video and plot
    # ############################################################################
    # video_env = make_vec_env(
    #     BaseAviaryKnownObstacle,
    #     env_kwargs=dict(
    #         waypoints=WAYPOINTS,
    #         obs=DEFAULT_OBS,
    #         act=DEFAULT_ACT,
    #         obstacles=DENSE_OBSTACLES[1],
    #         load_obs=True,
    #         gui=True,  # Enable GUI rendering for camera images
    #     ),
    #     n_envs=1,
    #     seed=0,
    #     vec_env_cls=DummyVecEnv,
    # )

    # # Set up video recording
    # video_env = VecVideoRecorder(
    #     video_env,
    #     video_folder=f"{filename}/videos",
    #     record_video_trigger=lambda step: step % 1e5 == 0,  # record every N timesteps
    #     video_length=int(1e3),
    #     name_prefix="ppo_eval",
    # )

    # frame = video_env.render()
    # cv2.imwrite(filename + "/video_env.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    # obs = video_env.reset()
    # done = False
    # max_steps = 2000
    # step_count = 0

    # while not done and step_count < max_steps:
    #     action, _ = model.predict(obs, deterministic=True)
    #     obs, _, done, _ = video_env.step(action)
    #     step_count += 1

    # video_env.close()  # Saves the video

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


if __name__ == "__main__":
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(
        description="Single agent reinforcement learning example script"
    )
    parser.add_argument(
        "--output_folder",
        default=DEFAULT_OUTPUT_FOLDER,
        type=str,
        help='Folder where to save logs (default: "results")',
        metavar="",
    )

    ARGS = parser.parse_args()

    run(**vars(ARGS))
