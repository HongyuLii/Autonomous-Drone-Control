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

import os
import time
from datetime import datetime
import argparse
import gymnasium as gym
import numpy as np
import torch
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

from FollowTrajectoryAviary import FollowTrajectoryAviary

from trajectory_planner.bfs import generate_trajectory
from obstacle import Obstacle

DEFAULT_GUI = True
DEFAULT_RECORD_VIDEO = False
DEFAULT_OUTPUT_FOLDER = "results"
DEFAULT_COLAB = False

DEFAULT_OBS = ObservationType("kin")  # 'kin' or 'rgb'
DEFAULT_ACT = ActionType("rpm")  # 'rpm' or 'pid' or 'vel' or 'one_d_rpm' or 'one_d_pid'
DEFAULT_AGENTS = 2
DEFAULT_MA = False


"""Set up waypoints"""

#### Initialize a bfs trajectory ######################
PERIOD = 12
NUM_WP = 240 * PERIOD

# Define start and end of the path (x, y, z)
initial_xyzs = np.array([[0.0, 0.0, 0.1]])
start_pos = np.array([0.0, 0.0, 0.1])
# INIT_XYZS[0].copy()  # start where drone 0 is initialized
end_pos = np.array([4.0, 4.0, 0.2])  # move 6 meters along x

additional_obstacles = [
    Obstacle(type_="small", base_cell=(9, 9)),
    Obstacle(type_="small", base_cell=(7, 4)),
    Obstacle(type_="small", base_cell=(10, 10)),
    Obstacle(type_="big", base_cell=(15, 15)),
]
# additional_obstacles = None

# Linearly interpolate between start and end
WAYPOINTS = generate_trajectory(start_pos, end_pos, NUM_WP, obstacles=additional_obstacles)

# TODO define some waypoints
# sparse_wps = np.array(
#     [
#         [0.0, 0.0, 0.1],  # start
#         [1.0, 0.0, 1.0],
#         [2.0, 0.0, 1.0],
#         [1.0, 0.0, 0.5],
#         [3.0, 2.0, 0.5],
#         [2.0, 0.0, 1.0],
#     ]
# )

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


# def interpolate(waypoints, resolution=0.1):
#     dists = np.cumsum(
#         [0] + [np.linalg.norm(waypoints[i + 1] - waypoints[i]) for i in range(len(waypoints) - 1)]
#     )
#     total_dist = dists[-1]
#     num_points = int(total_dist / resolution)
#     interp_fn = interp1d(dists, waypoints, axis=0, kind="linear")
#     return interp_fn(np.linspace(0, total_dist, num_points))


# WAYPOINTS = sparse_wps
# WAYPOINTS = interpolate(sparse_wps)


def run(
    multiagent=DEFAULT_MA,
    output_folder=DEFAULT_OUTPUT_FOLDER,
    gui=DEFAULT_GUI,
    plot=True,
    colab=DEFAULT_COLAB,
    record_video=DEFAULT_RECORD_VIDEO,
    local=True,
):

    N_ENVS = 32
    total_steps = 10e6

    timestamp = datetime.now().strftime("%m.%d.%Y_%H.%M.%S")
    filename = os.path.join(output_folder, "PPO-" + timestamp)
    os.makedirs(filename + "/", exist_ok=True)

    with open(f"{filename}/metadata.txt", "w") as f:
        f.write(
            f"Number of parallel envs: {N_ENVS}\nsteps: {total_steps}\ntarget reward: {target_reward}"
        )
        json.dumps(policy_kwargs)
        json.dumps(training_args)
        f.write(f"\ninitial: {initial_xyzs}\nWaypoints: {WAYPOINTS}")

    """Set up training and eval envs"""
    train_env = make_vec_env(
        FollowTrajectoryAviary,
        env_kwargs=dict(
            waypoints=WAYPOINTS,
            initial_xyzs=initial_xyzs,
            obs=DEFAULT_OBS,
            act=DEFAULT_ACT,
        ),
        n_envs=32,
        seed=0,
        vec_env_cls=SubprocVecEnv,
    )

    # train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    eval_env = make_vec_env(
        FollowTrajectoryAviary,
        env_kwargs=dict(
            waypoints=WAYPOINTS,
            obs=DEFAULT_OBS,
            act=DEFAULT_ACT,
            # user_debug_gui=False,
        ),
        n_envs=1,
        seed=0,
        vec_env_cls=SubprocVecEnv,  # instead of dummy vec env to suppress warnings
    )

    # Set up video recording
    eval_env = VecVideoRecorder(
        eval_env,
        video_folder=f"{filename}/videos",
        record_video_trigger=lambda step: step % 1e4 == 0,  # record every N timesteps
        video_length=10000,
        name_prefix="ppo_eval",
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
        eval_freq=5000,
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

    #### Save the model ########################################
    model.save(filename + "/final_model.zip")
    print(filename)

    # save rewards curve
    import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(
        description="Single agent reinforcement learning example script"
    )
    parser.add_argument(
        "--multiagent",
        default=DEFAULT_MA,
        type=str2bool,
        help="Whether to use example LeaderFollower instead of Hover (default: False)",
        metavar="",
    )
    parser.add_argument(
        "--gui",
        default=DEFAULT_GUI,
        type=str2bool,
        help="Whether to use PyBullet GUI (default: True)",
        metavar="",
    )
    parser.add_argument(
        "--record_video",
        default=DEFAULT_RECORD_VIDEO,
        type=str2bool,
        help="Whether to record a video (default: False)",
        metavar="",
    )
    parser.add_argument(
        "--output_folder",
        default=DEFAULT_OUTPUT_FOLDER,
        type=str,
        help='Folder where to save logs (default: "results")',
        metavar="",
    )
    parser.add_argument(
        "--colab",
        default=DEFAULT_COLAB,
        type=bool,
        help='Whether example is being run by a notebook (default: "False")',
        metavar="",
    )
    ARGS = parser.parse_args()

    run(**vars(ARGS))
