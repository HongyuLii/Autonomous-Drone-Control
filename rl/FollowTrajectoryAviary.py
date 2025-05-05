import numpy as np
import pybullet as p
import cv2


from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl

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
        wp_threshold: float = 0.05,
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
        self.render_mode = "rgb_array"
        self.wp_reward_scale = np.ones(len(waypoints))

        #PID controller, PID rpms
        self.pid_ctrl = DSLPIDControl(drone_model=drone_model)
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

        # self.TARGET_POS = np.array([0, 0, 1])
        self.EPISODE_LEN_SEC = 30

        # time / physics frequency
        self.steps_per_episode = self.EPISODE_LEN_SEC / self.PYB_FREQ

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

        # Adding PID as reference, generate PID RPMs
        # Use the same format as computeControlFromState expects
        self.action = action
        prev_state = self._getDroneStateVector(0)
        target_pos = self.waypoints[self.current_wp_idx]
        target_rpy = np.zeros(3)  # Level flight

        # PID reference RPMs (for drone 0)
        self.rpms_pid[0], _, _ = self.pid_ctrl.computeControlFromState(
            control_timestep=1/self.CTRL_FREQ,
            state=prev_state,
            target_pos=target_pos,
            target_rpy=target_rpy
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
        target = self.waypoints[self.current_wp_idx]

        previous_wp = self.waypoints[max(0, self.current_wp_idx - 1)]

        # print(f"DEBUG [COMPUTE_REWARD]: position: {state[0:3]}, target: {target}")

        # base reward computed from distance to the target waypoint. Don't allow negative returns
        dist = np.linalg.norm(target - state[0:3])
        ret = 1.0 / (1.0 + dist**2)  # smoother reward

        #Update based on PID rpm reference
        if self.action.ndim == 2:
            action_rpm = self.action[0]  # (1, 4) → (4,)
        else:
            action_rpm = self.action      # already (4,)
        
        rpm_error = np.linalg.norm(action_rpm - self.rpms_pid[0])
        ret -= 0.001 * rpm_error
        ### ends here

        # add reward if it moves toward the next waypoint
        progress = np.linalg.norm(previous_wp - state[0:3]) - dist
        ret += np.clip(progress, 0, 0.5)

        # add bonus for reaching waypoint, discount the reward for reaching it later
        time_penalty = self.step_counter / self.steps_per_episode
        if np.linalg.norm(state[0:3] - target) < self.wp_threshold:
            ret += 1.0 * max(0.0, 1.0 - time_penalty)

        # scale a penalty with the number of timesteps to encourage moving
        # ret -= 0.001 * self.step_counter # NOTE, maybe uncomment this

        # we want to incentivize the drone to take off
        # if not self.reached_altitude:
        #     # more incentivizing
        #     if state[2] >= 0.99:
        #         self.reached_altitude = True
        #     else:
        #         ret -= 0.5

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

        target_pos = self.pos[0]  # 0th drone from baseAviary env

        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=target_pos.tolist(),  # Look at drone
            distance=3.0,  # Distance from target
            yaw=45,  # Horizontal angle (deg)
            pitch=-30,  # Vertical angle (deg)
            roll=0,  # Camera roll
            upAxisIndex=2,  # Z-up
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
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=self.CLIENT,
        )

        frame = np.array(px, dtype=np.uint8)[..., :3]
        frame = np.ascontiguousarray(frame)

        state = self._getDroneStateVector(0)
        pos = state[0:3]
        text = f"Pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})"

        # Draw white text at top-left
        cv2.putText(
            frame,
            text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),  # BGR white
            2,
            lineType=cv2.LINE_AA,
        )

        return frame  # jsut rgb frame
