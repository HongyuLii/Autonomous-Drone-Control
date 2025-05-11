import numpy as np
import pybullet as p
import cv2
from typing import List

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

# for sb3 callback
from stable_baselines3.common.callbacks import BaseCallback

from obstacle import Obstacle
from trajectory_planner.bfs import world_to_cell

# NOTE: we load in the obstacle classes directly to make this compatible with the bfs code
from test_scenarios import DENSE_OBSTACLES
from trajectory_planner.bfs import cell_to_world
from gymnasium.spaces import Box


class BaseAviaryKnownObstacle(BaseRLAviary):
    """
    Single agent RL problem: learn to fly a trajectory of interpolated 3d coordinates.

    The env computes reward based on how far along the trajectory the drone is.
    We want to avoid having the model learn to just hang around the beginning of the environment and collect +1 rewards.

    NOTE
        We precompute the collision coordinates for the drone in the base class based off of the mesh.
        Time permitting we will add vision based collision avoidance to the drones in further environments.

        We also add consideration for proximity to the obstacles.
        The policy trained with this preferential information can be used to help train an end to end policy

    TODO
        Set target reward depending on the waypoints such that each successful point yields a reward of 1
        Add obstacles, collision checking and out of bounds settings
        Add reward function for freeform training

    """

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
                [0, 0, 0],  # [0] MIN
                [4, 4, 1],  # [1] MAX
            ]
        ),
        grid=None,
        obs: ObservationType = ObservationType.KIN,
        act: ActionType = ActionType.PID,
    ):
        self.obs = obs

        # Trajectory following waypoints
        self.waypoints = waypoints
        self.current_wp_idx = 0
        self.wp_threshold = wp_threshold  # how close to the waypoint we want to get
        self.target_waypoint = waypoints[self.current_wp_idx]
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

        self.EPISODE_LEN_SEC = 30
        self.steps_per_episode = self.EPISODE_LEN_SEC / self.PYB_FREQ  # 240hz

        if self.load_obs:
            self.OBSTACLE_IDS = self._spawn_obstacles()
        else:
            self.OBSTACLE_IDS = []

        # print(f"[DEBUG]: kf: {self.KF:.3e}, km: {self.KM:.3e}")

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

            # p.changeDynamics(
            #     obstacle_id,
            #     linkIndex=-1,
            #     mass=0,
            #     lateralFriction=1.0,
            #     physicsClientId=self.CLIENT,
            # )

            # p.setCollisionFilterGroupMask(
            #     obstacle_id,
            #     linkIndexA=-1,
            #     collisionFilterGroup=0,
            #     collisionFilterMask=0,
            #     physicsClientId=self.CLIENT,
            # )
            obs_ids.append(obstacle_id)
            assert obstacle_id >= 0, f"Failed to load obstacle {urdf} at {pos}"

        return obs_ids

    """ Training functions """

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

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        self._update_target_waypoint(pos)

        return obs, reward, terminated, truncated, info

    def _update_target_waypoint(self, pos):
        """
        NOTE
            Handles multiple waypoints in the threshold
            Too dense waypoints may crash training otherwise
        """

        while self.current_wp_idx < len(self.waypoints):
            target = self.waypoints[self.current_wp_idx]
            dist = np.linalg.norm(pos - target)

            if dist < self.wp_threshold:
                self.current_wp_idx += 1
            else:
                break

        if self.current_wp_idx >= len(self.waypoints):  # handle overshooting, truncate ends this
            self.current_wp_idx = len(self.waypoints) - 1

        self.target_waypoint = self.waypoints[self.current_wp_idx]
    
    def _computeObs(self):
        obs = super()._computeObs()

        obs_list = [obs]

        drone_pos = self._getDroneStateVector(0)[0:3]
        obs_list.append(drone_pos.reshape(1, -1))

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

        state = self._getDroneStateVector(0)
        target = self.waypoints[self.current_wp_idx]
        pos = state[0:3]

        ret = 1.0 / (1.0 + np.linalg.norm(target - pos) ** 2)

        if self.obs == ObservationType.KIN:
            quat = self._getDroneStateVector(0)[3:7]
            forward = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)[:, 0]
            to_target = target - pos
            alignment = np.dot(forward, to_target) / (
                np.linalg.norm(forward) * np.linalg.norm(to_target) + 1e-8
            )
            ret += 0.2 * np.clip(alignment, 0.0, 1.0)

        if self.collision:
            ret -= 0.5

        if (
            self.wp_reward_scale[self.current_wp_idx] > 0
            and np.linalg.norm(target - pos) < self.wp_threshold
        ):
            ret += 1.0
            self.wp_reward_scale[self.current_wp_idx] = 0.0

        # print(f"DEBUG [COMPUTE_REWARD]: position: {state[0:3]}, target: {target}")

        return np.clip(ret, -10, 10)

    def _computeTerminated(self):
        """Computes the current done value.

        Returns
        -------
        bool
            Whether the current episode is done. We are done when crash or reach the final waypoint

        """
        state = self._getDroneStateVector(0)
        if self.current_wp_idx >= len(self.waypoints) - 1:
            if np.linalg.norm(state[0:3] - self.waypoints[-1]) < self.wp_threshold:
                return True
            # print(f"DEBUG [compute_terminated]: episode done")
        return False

    def _computeInfo(self):
        state = self._getDroneStateVector(0)

        return {
            "crashed": state[2] < 0.05 or abs(state[6]) > 0.5 or abs(state[7]) > 0.5,
            "final_waypoint_reached": (
                self.current_wp_idx == len(self.waypoints) - 1
                and np.linalg.norm(state[0:3] - self.waypoints[-1]) < self.wp_threshold
            ),
            # "out_of_bounds": np.any((state[0:3] < self.BOUNDS[0]) | (state[0:3] > self.BOUNDS[1])),
            # "collision": self.collision,
        }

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
            self.collision = True
            return True

        if np.any((pos < self.BOUNDS[0]) | (pos > self.BOUNDS[1])):
            self.oob = True
            return True

        if abs(state[7]) > 0.4 or abs(state[8]) > 0.4:  # Truncate when the drone is too tilted
            return True

        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True

        return False

    """ Physical env functions"""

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


if __name__ == "__main__":
    from test_scenarios import DENSE_OBSTACLES

    WAYPOINTS = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
    env = BaseAviaryKnownObstacle(
        waypoints=WAYPOINTS,
        obs=ObservationType.KIN,
        act=ActionType.ONE_D_RPM,
        gui=False,
        obstacles=DENSE_OBSTACLES[1],
        load_obs=True,
        # render_mode="rgb_array",
    )
    frame = env.render()

    import cv2

    cv2.imwrite("test_render.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
