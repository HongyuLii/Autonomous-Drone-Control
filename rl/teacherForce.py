import numpy as np
import pybullet as p
import cv2
from typing import List

from gym_pybullet_drones.control.DSLPIDControl import DDSLPIDControlSLPIDControl
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

# for sb3 callback
from stable_baselines3.common.callbacks import BaseCallback
from test_scenarios import DENSE_OBSTACLES
from trajectory_planner.bfs import cell_to_world
from trajectory_planner.bfs import world_to_cell
from obstacle import Obstacle

from gymnasium.spaces import Box


class TeacherForceAviary(BaseRLAviary):
    """
    Single agent RL problem: learn to fly a trajectory of interpolated 3d coordinates.

    The env computes reward based on how far along the trajectory the drone is.
    We want to avoid having the model learn to just hang around the beginning of the environment and collect +1 rewards.

    TODO
        Set target reward depending on the waypoints such that each successful point yields a reward of 1
    """

    ################################################################################

    def __init__(
        self,
        waypoints: np.array = None,
        wp_threshold: float = 0.15,
        final_bonus: float = 2.0,
        drone_model: DroneModel = DroneModel.CF2X,
        initial_xyzs=None,
        initial_rpys=None,
        physics: Physics = Physics.PYB,
        pyb_freq: int = 240,
        ctrl_freq: int = 30,
        gui=False,
        record=False,
        obstacles: List[Obstacle] = [],  # is a list of p.loadURDF objects
        load_obs=False,
        bounds: np.array = np.array(  # we draw a square between the bottom and top corner
            [  # can set an implicit max height here
                [-1, -1, 0],  # [0] MIN
                [4, 4, 1],  # [1] MAX
            ]
        ),
        grid=None,
        obs: ObservationType = ObservationType.KIN,
        act: ActionType = ActionType.RPM,
    ):

        # Trajectory following waypoints
        self.obs = obs

        # Trajectory following waypoints
        self.waypoints = waypoints
        self.current_wp_idx = 0
        self.wp_threshold = wp_threshold  # how close to the waypoint we want to get
        self.target_waypoint = None
        self.final_bonus = final_bonus
        self.reached_altitude = False
        self.render_mode = "rgb_array"
        self.wp_reward_scale = np.ones(len(waypoints))
        self.BOUNDS = bounds
        self.collision = False
        self.oob = False
        self.load_obs = load_obs
        self.obstacles = obstacles
        self.grid = grid

        # PID controller, PID rpms
        self.pid_ctrl = DDSLPIDControlSLPIDControl(drone_model=drone_model)
        self.rpms_pid = np.zeros((1, 4))  # Store latest reference RPMs
        self.action = None

        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=act,
        )

        obs_size = self._computeObs().shape[1]
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(1, obs_size), dtype=np.float32
        )

        self.EPISODE_LEN_SEC = 60
        self.steps_per_episode = self.EPISODE_LEN_SEC / self.PYB_FREQ  # 240hz

        if self.load_obs:
            self.OBSTACLE_IDS = self._spawn_obstacles()
        else:
            self.OBSTACLE_IDS = []

        # print(f"[DEBUG]: kf: {self.KF:.3e}, km: {self.KM:.3e}")
        # check if it being parsed properly to avoid rounding errors

    def _spawn_obstacles(self):
        """This is designed to work with the obstacles class"""
        obs_ids = []
        for o in self.obstacles:
            type = o.type
            urdf = o.urdf
            scale = o.scale

            i, j = o.base_cell
            w, h = o.size

            # Compute the center of the obstacle (middle of occupied cells)
            center_i = i + (w - 1) / 2
            center_j = j + (h - 1) / 2

            pos = cell_to_world(center_i, center_j)

            obstacle_id = p.loadURDF(
                urdf,
                [pos[0], pos[1], 0.2],  # z=0.1
                p.getQuaternionFromEuler([0, 0, 0]),
                globalScaling=scale,
                physicsClientId=self.CLIENT,
                useFixedBase=True,
            )

            p.changeVisualShape(
                objectUniqueId=obstacle_id,
                linkIndex=-1,
                rgbaColor=[1, 0, 0, 1],  # red, fully opaque
                physicsClientId=self.CLIENT,
            )

            obs_ids.append(obstacle_id)
            assert obstacle_id >= 0, f"Failed to load obstacle {urdf} at {pos}"

        return obs_ids

    ################################################################################

    def reset(self, seed=None, options=None):
        """
        Goes on top of BaseAviary reset function, just add in zeroing the waypoint index
        """
        obs = super().reset(seed=seed, options=options)

        self.current_wp_idx = 0
        self.collision = False
        self.oob = False
        self.reached_altitude = False
        self.wp_reward_scale = np.ones(len(self.waypoints))
        self.target_waypoint = None

        if self.load_obs:
            self.OBSTACLE_IDS = self._spawn_obstacles()
        else:
            self.OBSTACLE_IDS = []

        return obs

    ################################################################################

    def step(self, action):

        # Adding PID as reference, generate PID RPMs
        # Use the same format as computeControlFromState expects
        self.action = action
        prev_state = self._getDroneStateVector(0)
        target_pos = self.waypoints[self.current_wp_idx]
        target_rpy = np.zeros(3)  # Level flight

        # PID reference RPMs (for drone 0)
        self.rpms_pid[0], _, _ = self.pid_ctrl.computeControlFromState(
            control_timestep=1 / self.CTRL_FREQ,
            state=prev_state,
            target_pos=target_pos,
            # target_rpy=target_rpy,
        )

        obs, reward, terminated, truncated, info = super().step(action)
        state = self._getDroneStateVector(0)
        pos = state[0:3]

        self._update_target_waypoint(pos)
        if terminated:
            print(
                f"[DEBUG] Terminated at step 1: z = {pos[2]}, vel = {state[10:13]}, rpy = {state[7:10]}"
            )
        return obs, reward, terminated, truncated, info

    def _computeObs(self):
        obs = super()._computeObs()

        # Add PID reference RPMs to observation
        pid_signal = self.rpms_pid[0]  # shape: (4,)
        obs = np.concatenate([obs, pid_signal.reshape(1, -1)], axis=1)

        obs_list = [obs]

        drone_pos = self._getDroneStateVector(0)[0:3]
        obs_list.append(drone_pos.reshape(1,-1))

        N = 5
        remaining = self.waypoints[self.current_wp_idx : self.current_wp_idx + N]
        if len(remaining) < N:
            padding = np.zeros((N - len(remaining), 3))
            next_waypoints = np.concatenate([remaining, padding], axis=0)
        else:
            next_waypoints = remaining

        obs_list.append(next_waypoints.flatten().reshape(1, -1))

        for i in range(self.grid.shape[0]):
            for j in range(self.grid.shape[1]):
                if self.grid[i, j] == 1:
                    obs_pos = cell_to_world(i, j)
                    obs_list.append(obs_pos[:2].reshape(1, -1))

        # print(obs_list)

        # return final obs
        obs = np.concatenate(obs_list, axis=1)
        return obs

    ################################################################################

    def _update_target_waypoint(self, pos):
        while self.current_wp_idx < len(self.waypoints):
            target = self.waypoints[self.current_wp_idx]
            dist = np.linalg.norm(pos - target)

            if dist < self.wp_threshold:
                self.current_wp_idx += 1
            else:
                break

    ################################################################################

    def _computeReward(self):
        """Computes the current reward value.

        We have an interpolated trajectory so we want to compute the reward based off of progression along it

        Only allow one reward for a waypoint. This means that the drone won't get rewarded for hanging out at a waypoint without moving.

        NOTE
        Add penalities for idleness, hanging around previous locations for too long
            - add very low exp increasing penalty for idleness --> don't penalize random idleness early on but more later
            - add penalty for staying too close to the previous waypoint --> we want to encourage the drone to advance to the next wps

        TODO
            - don't reward waypoints twice to prevent up down oscillation
            - give some + incentive for getting closer to the final goal throughout

        Returns
        -------
        float
            The reward.

        """

        # TODO: extra_loss = NORM(RPM from PID RPM from RL)

        state = self._getDroneStateVector(0)
        final_target = self.waypoints[-1]
        target = self.waypoints[self.current_wp_idx]

        previous_wp = self.waypoints[max(0, self.current_wp_idx - 1)]

        # print(f"DEBUG [COMPUTE_REWARD]: position: {state[0:3]}, target: {target}")

        # base reward computed from distance to the target waypoint. Don't allow negative returns
        dist = np.linalg.norm(target - state[0:3])
        ret = 1.0 / (1.0 + dist**2)  # smoother reward

        # base reward computed from distance to the final waypoint. Don't allow negative returns
        dist2 = np.linalg.norm(final_target - state[0:3])
        ret += 0.5 * (1.0 / (1.0 + dist2**2))  # smoother reward

        # Update based on PID rpm reference
        if self.action.ndim == 2:
            action_rpm = self.action[0]  # (1, 4) → (4,)
        else:
            action_rpm = self.action  # already (4,)

        rpm_error = np.linalg.norm(action_rpm - self.rpms_pid[0])
        ret -= np.clip(rpm_error, 0.0, 5.0)

        # add reward if it moves toward the next waypoint
        progress = np.linalg.norm(previous_wp - state[0:3]) - dist
        ret += np.clip(progress, 0, 0.5)

        # add bonus for reaching waypoint, discount the reward for reaching it later
        time_penalty = self.step_counter / self.steps_per_episode
        if np.linalg.norm(state[0:3] - target) < self.wp_threshold:
            ret += 1.0 * max(0.0, 1.0 - time_penalty)

        # encourage having velocity
        if np.linalg.norm(state[10:13]) < 0.1:
            ret -= 0.01

        # # add proximity term
        proximity = np.linalg.norm(state[0:3] - self.waypoints[-1])
        prox_scale = 1 / (1 + proximity)  # for no div by 0
        ret += prox_scale

        # if we are at the final waypoint we want to give more reward
        if self.current_wp_idx == len(self.waypoints) - 1:
            if proximity < self.wp_threshold:
                ret += 2.0 * max(0.0, 1.0 - time_penalty)

        return ret
        # return np.clip(ret, -10, 10)

    ################################################################################

    def _computeTerminated(self):
        """Computes the current done value.

        Returns
        -------
        bool
            Whether the current episode is done. We are done when crash or reach the final waypoint

        """
        state = self._getDroneStateVector(0)
        if self.current_wp_idx == len(self.waypoints) - 1:
            if np.linalg.norm(state[0:3] - self.waypoints[-1]) < self.wp_threshold:
                return True
            # print(f"DEBUG [compute_terminated]: episode done")
        return False

    ################################################################################
    def _computeTruncated(self):
        """Computes the current truncated value.

        Test truncating later to give more reward signal for random actions

        Returns
        -------
        bool
            Whether the current episode timed out.

        """

        state = self._getDroneStateVector(0)
        pos = state[0:3]  # 0,1,2

        # use grid to check for collisiosn
        x, y = world_to_cell(pos)
        if self.grid[x, y] == 1:
            print(f"DEBUG: TRUNCATED: Collision ")
            self.collision = True
            return True

        states = np.array([self._getDroneStateVector(i) for i in range(self.NUM_DRONES)])
        for i in range(self.NUM_DRONES):
            if (
                abs(states[i][0]) > 15.0
                or abs(states[i][1]) > 15.0
                or states[i][2] > 15.0  # Truncate when a drones is too far away
                or abs(states[i][7]) > 1.0
                or abs(states[i][8]) > 1.0  # Truncate when a drone is too tilted
            ):
                return True

        state = self._getDroneStateVector(0)
        if state[2] < 0.05:
            return True

        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        else:
            return False

    ################################################################################
    def _computeInfo(self):
        state = self._getDroneStateVector(0)
        return {
            "crashed": state[2] < 0.05 or abs(state[6]) > 0.5 or abs(state[7]) > 0.5,
            "final_waypoint_reached": (
                self.current_wp_idx == len(self.waypoints) - 1
                and np.linalg.norm(state[0:3] - self.waypoints[-1]) < self.wp_threshold
            ),
        }

    ################################################################################


def render(self, mode="rgb_array"):
    """
    Custom render function to visualize training and testing
    """
    if mode != "rgb_array":
        return super().render(mode=mode)  # fallback to BaseAviary render

    """ Third person camera following the drone """
    cam_distance = 1
    cam_height = 0.5

    state = self._getDroneStateVector(0)
    pos = state[0:3]  # x, y, z
    yaw = state[9]

    offset_x = -cam_distance * np.cos(yaw)
    offset_y = -cam_distance * np.sin(yaw)
    offset_z = cam_height

    cam_pos = pos + np.array([offset_x, offset_y, offset_z])

    view_matrix_follow = p.computeViewMatrix(
        cameraEyePosition=cam_pos.tolist(),  # Look at drone
        cameraTargetPosition=pos.tolist(),
        cameraUpVector=[0, 0, 1],
        physicsClientId=self.CLIENT,
    )

    proj_matrix = p.computeProjectionMatrixFOV(
        fov=60,
        aspect=1.0,
        nearVal=0.1,
        farVal=100.0,
    )

    (_, _, px, _, _) = p.getCameraImage(
        width=640,
        height=480,
        viewMatrix=view_matrix_follow,
        projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
        physicsClientId=self.CLIENT,
    )

    frame_follow = np.array(px, dtype=np.uint8)[..., :3]
    frame_follow = np.ascontiguousarray(frame_follow)

    """Birds eye view camera"""
    # Center above midpoint of trajectory
    start_wp = self.waypoints[0]
    final_wp = self.waypoints[-1]
    mid_point = (start_wp + final_wp) / 2

    view_matrix_bird = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=mid_point.tolist(),
        distance=4.0,
        yaw=0,
        pitch=-89.9,
        roll=0,
        upAxisIndex=2,
        physicsClientId=self.CLIENT,
    )

    _, _, px_bird, _, _ = p.getCameraImage(
        width=640,
        height=480,
        viewMatrix=view_matrix_bird,
        projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
        physicsClientId=self.CLIENT,
    )

    frame_bird = np.array(px_bird, dtype=np.uint8)[..., :3]
    frame_bird = np.ascontiguousarray(frame_bird)

    combined = np.concatenate((frame_bird, frame_follow), axis=1)  # shape: (480, 1280, 3)

    state = self._getDroneStateVector(0)
    pos = state[0:3]
    text = f"Pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}), Target: {self.target_waypoint}, Obstacles: {len(self.OBSTACLE_IDS)}, Collision: {self.collision}"

    # Draw text at top-left
    cv2.putText(
        combined,
        text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
        lineType=cv2.LINE_AA,
    )

    return combined
