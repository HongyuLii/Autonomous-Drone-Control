import numpy as np

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType
from trajectory_planner.bfs import cell_to_world, world_to_cell, generate_trajectory

class PathFollowingAviary(BaseRLAviary):
    """Single agent RL problem: hover at position."""

    ################################################################################
    
    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 48,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN,
                 act: ActionType=ActionType.PID
                 ):
        """Initialization of a single agent RL environment.

        Using the generic single agent RL superclass.

        Parameters
        ----------
        drone_model : DroneModel, optional
            The desired drone type (detailed in an .urdf file in folder `assets`).
        initial_xyzs: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial XYZ position of the drones.
        initial_rpys: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial orientations of the drones (in radians).
        physics : Physics, optional
            The desired implementation of PyBullet physics/custom dynamics.
        pyb_freq : int, optional
            The frequency at which PyBullet steps (a multiple of ctrl_freq).
        ctrl_freq : int, optional
            The frequency at which the environment steps.
        gui : bool, optional
            Whether to use PyBullet's GUI.
        record : bool, optional
            Whether to save a video of the simulation.
        obs : ObservationType, optional
            The type of observation space (kinematic information or vision)
        act : ActionType, optional
            The type of action space (1 or 3D; RPMS, thurst and torques, or waypoint with PID control)

        """
        self.INIT_XYZS = np.array([[0.0, 0.0, 0.2]])
        # Define start and end of the path (x, y, z)
        start_pos = self.INIT_XYZS[0].copy()
        #INIT_XYZS[0].copy()  # start where drone 0 is initialized
        end_pos = np.array([2.0, 2.0, 0.2])  # move 6 meters along x

        self._goal_reached = False 

        self.TRAJ = generate_trajectory(
            start_pos,
            end_pos,
            num_points=60
        )
        self.traj_idx = 0
        self.TARGET_POS = self.TRAJ[self.traj_idx]



        self.EPISODE_LEN_SEC = 8
        super().__init__(drone_model=drone_model,
                         num_drones=1,
                         initial_xyzs=self.INIT_XYZS,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act
                         )
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._goal_reached = False
        return self._computeObs(), {}

    def _preprocessAction(self, action):
        if self.ACT_TYPE == ActionType.PID:
            action = np.array(action)
            if action.ndim == 1:
                action = action.reshape(1, -1)
            
            z_fixed = 0.2
            action[:, 2] = z_fixed  # Lock z height

            # If shape is (1, 3), pad to (1, 4) by appending yaw=0.0
            if action.shape[1] == 3:
                action = np.hstack([action, np.zeros((action.shape[0], 1))])

        return action


    ################################################################################

    
    def _computeReward(self):
        pos = self._getDroneStateVector(0)[:3]
        dist = np.linalg.norm(self.TARGET_POS - pos)
        reward = np.exp(-dist / 0.5) * 5.0
        if dist < 0.2:
            reward += 10.0
        return reward

    
        # state = self._getDroneStateVector(0)
        # pos = state[0:3]
        # dist = np.linalg.norm(self.TARGET_POS - pos)

        # # Dense distance-based reward
        # reward = np.exp(-dist) * 5.0  # Smoother gradient than linear

        # # Bonus if within the target cell
        # cell = world_to_cell(pos)
        # if cell == self.TARGET_CELL:
        #     reward += 10.0  # Small bonus for staying
        #     if not self._goal_reached:
        #         reward += 15.0  # Large bonus the first time
        #         self._goal_reached = True
        
        # # if not 0.15<=pos[2]<=0.25:
        # #     reward -= 2.0

        # # Penalty if out of bounds
        # if pos[0] < 0 or pos[0] > 5 or pos[1] < 0 or pos[1] > 5:
        #     reward -= 5.0

        # return reward

    ################################################################################
    
    def _computeTerminated(self):
        """Computes the current done value.

        Returns
        -------
        bool
            Whether the current episode is done.

        """
        return False
        state = self._getDroneStateVector(0)
        if world_to_cell(state[0:3]) == self.TARGET_CELL:
            return True
        else:
            return False
        
    ################################################################################
    
    def _computeTruncated(self):
        """Computes the current truncated value.

        Returns
        -------
        bool
            Whether the current episode timed out.

        """
        state = self._getDroneStateVector(0)
        x, y, z = state[0:3]

        if not (0.15 <= z <= 0.25):
            return True
        if not (0.0 <= x <= 4.0 and 0.0 <= y <= 4.0):
            return True  # End the episode
        if (abs(state[0]) > 1.5 or abs(state[1]) > 1.5 or state[2] > 2.0 # Truncate when the drone is too far away
             or abs(state[7]) > .4 or abs(state[8]) > .4 # Truncate when the drone is too tilted
        ):
            return True
        if self.step_counter/self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        else:
            return False

    ################################################################################
    
    def _computeInfo(self):
        """Computes the current info dict(s).

        Unused.

        Returns
        -------
        dict[str, int]
            Dummy value.

        """
        return {"answer": 42} #### Calculated by the Deep Thought supercomputer in 7.5M years
