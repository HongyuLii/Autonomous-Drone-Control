import numpy as np

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

# for sb3 callback
from stable_baselines3.common.callbacks import BaseCallback


class FollowTrajectoryAviary(BaseRLAviary):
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
        wp_threshold: float = 0.25,
        final_bonus: float = 2.0,
        drone_model: DroneModel = DroneModel.CF2X,
        initial_xyzs=None,
        initial_rpys=None,
        physics: Physics = Physics.PYB,
        pyb_freq: int = 240,
        ctrl_freq: int = 30,
        gui=False,
        record=False,
        obs: ObservationType = ObservationType.KIN,
        act: ActionType = ActionType.RPM,
    ):

        # Trajectory following waypoints
        self.waypoints = waypoints
        self.current_wp_idx = 0
        self.wp_threshold = wp_threshold  # how close to the waypoint we want to get
        self.target_waypoint = None
        self.final_bonus = final_bonus
        self.reached_altitude = False

        # self.TARGET_POS = np.array([0, 0, 1])
        self.EPISODE_LEN_SEC = 10 * 60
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

        # print(f"[DEBUG]: kf: {self.KF:.3e}, km: {self.KM:.3e}")
        # check if it being parsed properly to avoid rounding errors

    ################################################################################

    def reset(self, seed=None, options=None):
        """
        Goes on top of BaseAviary reset function, just add in zeroing the waypoint index
        """
        self.current_wp_idx = 0
        # print(f"DEBUG [RESET]")
        # pos = self._getDroneStateVector(0)[0:3]
        # print(f"[DEBUG] Drone initial position: {pos}")
        return super().reset(seed=seed, options=options)

    ################################################################################

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        self._update_target_waypoint(pos)
        if terminated:
            print(
                f"[DEBUG] Terminated at step 1: z = {pos[2]}, vel = {state[10:13]}, rpy = {state[7:10]}"
            )
        return obs, reward, terminated, truncated, info

    ################################################################################

    def _update_target_waypoint(self, pos):
        target = self.waypoints[self.current_wp_idx]
        if np.linalg.norm(pos - target) < self.wp_threshold:
            # print(
            #     f"DEBUG [update_wp]: updating waypoint: {self.current_wp_idx}, total wps: {len(self.waypoints)}"
            # )
            self.current_wp_idx = min(self.current_wp_idx + 1, len(self.waypoints) - 1)

    ################################################################################

    def _computeReward(self):
        """Computes the current reward value.

        We have an interpolated trajectory so we want to compute the reward based off of progression along it

        Returns
        -------
        float
            The reward.

        """
        state = self._getDroneStateVector(0)
        target = self.waypoints[self.current_wp_idx]

        # print(f"DEBUG [COMPUTE_REWARD]: position: {state[0:3]}, target: {target}")

        ret = max(0, 2 - np.linalg.norm(target - state[0:3]))

        # if we are at the final waypoint we want to give more reward
        if self.current_wp_idx == len(self.waypoints) - 1:
            if np.linalg.norm(state[0:3] - self.waypoints[-1]) < self.wp_threshold:
                ret *= 2.0

        if not self.reached_altitude and state[3] >= 0.95:
            reward += 10.0
            self.reached_altitude = True  # Use env state to prevent repeat reward
        return ret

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
