"""Script demonstrating the joint use of simulation and control.

The simulation is run by a `CtrlAviary` environment.
The control is given by the PID implementation in `DSLPIDControl`.

Example
-------
In a terminal, run as:

    $ python pid.py

Notes
-----
The drones move, at different altitudes, along cicular trajectories 
in the X-Y plane, around point (0, -.3).

"""
import os
import time
import argparse
from datetime import datetime
import pdb
import math
import json
import random
import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync, str2bool
from trajectory_planner.bfs import generate_trajectory
from trajectory_planner.bfs import cell_to_world, world_to_cell
from trajectory_planner.obstacle import Obstacle

from Control.mpc_control import MPControl
from Control.mpc_setup import setup_mpc

from test_scenarios import test_scenarios_2, DENSE_OBSTACLES, test_scenarios_3


DEFAULT_DRONES = DroneModel("cf2x")
DEFAULT_NUM_DRONES = 1
DEFAULT_PHYSICS = Physics("pyb")
DEFAULT_GUI = False
DEFAULT_RECORD_VISION = False
DEFAULT_PLOT = True
DEFAULT_USER_DEBUG_GUI = False
DEFAULT_OBSTACLES = False
DEFAULT_SIMULATION_FREQ_HZ = 240
DEFAULT_CONTROL_FREQ_HZ = 48
DEFAULT_DURATION_SEC = 12
DEFAULT_OUTPUT_FOLDER = 'results'
DEFAULT_COLAB = False

def run(
        drone=DEFAULT_DRONES,
        num_drones=DEFAULT_NUM_DRONES,
        physics=DEFAULT_PHYSICS,
        gui=DEFAULT_GUI,
        record_video=DEFAULT_RECORD_VISION,
        plot=DEFAULT_PLOT,
        user_debug_gui=DEFAULT_USER_DEBUG_GUI,
        obstacles=DEFAULT_OBSTACLES,
        simulation_freq_hz=DEFAULT_SIMULATION_FREQ_HZ,
        control_freq_hz=DEFAULT_CONTROL_FREQ_HZ,
        duration_sec=DEFAULT_DURATION_SEC,
        output_folder=DEFAULT_OUTPUT_FOLDER,
        colab=DEFAULT_COLAB
        ):
    #### Initialize the simulation #############################
    H = 0.15  # Set desired flight altitude
    INIT_XYZS = np.array([[0.0, 0.0, H]])  # Start all drones at (0, 0, 0.5)
    INIT_RPYS = np.array([[0, 0, 0]])  # No initial rotation

    #### Initialize a bfs trajectory ######################
    PERIOD = 10
    NUM_WP = control_freq_hz * PERIOD

    # Define start and end of the path (x, y, z)
    start_pos = INIT_XYZS[0].copy()
    
    results = []

    for obs_idx, obstacle_setup in enumerate([DENSE_OBSTACLES[2]]):
        for target_idx, target in enumerate(test_scenarios_3):
            end_pos = target
            additional_obstacles = None

            try:
            # Linearly interpolate between start and end
                TARGET_POS = generate_trajectory(start_pos, end_pos, 25, obstacles=additional_obstacles)
            except ValueError as e:
                results.append({
                    "obs_index": obs_idx,
                    "target_index": target_idx,
                    "target": target.tolist(),
                    "status": 5,  # No path found
                    "error": str(e)
                })
                continue
            # Extend trajectory by 1 second at control frequency
            num_extra_steps = control_freq_hz * 1  # 1 second worth of steps
            last_pos = TARGET_POS[-1]
            extra = np.tile(last_pos, (num_extra_steps, 1))
            TARGET_POS = np.vstack([TARGET_POS, extra])

            target_cell = world_to_cell(TARGET_POS[-1])

            #### Create the environment ################################
            env = CtrlAviary(drone_model=drone,
                                num_drones=num_drones,
                                initial_xyzs=INIT_XYZS,
                                initial_rpys=INIT_RPYS,
                                physics=physics,
                                neighbourhood_radius=10,
                                pyb_freq=simulation_freq_hz,
                                ctrl_freq=control_freq_hz,
                                gui=gui,
                                record=record_video,
                                obstacles=obstacles,
                                user_debug_gui=user_debug_gui
                                )

            #### Obtain the PyBullet Client ID from the environment ####
            PYB_CLIENT = env.getPyBulletClient()

            ## add obstacles to env
            # if additional_obstacles:
            #     for obs in additional_obstacles:
            #         obs.spawn_in_sim(env)

            #### Initialize the logger #################################
            logger = Logger(logging_freq_hz=control_freq_hz,
                            num_drones=num_drones,
                            output_folder=output_folder,
                            colab=colab
                            )

            #### Initialize the controllers ############################

            model = MPControl().get_model() # mpc controller

            if drone in [DroneModel.CF2X, DroneModel.CF2P]: #pid controller
                ctrl = DSLPIDControl(drone_model=drone)

            #### Run the simulation ####################################
            action = np.zeros((1,4))

            errors = []        # List to store error at each step
            total_error = 0.0  # Sum of all errors
            finish_status = 4 #timeout
            #input("🛫 Press Enter to start the simulation...")
            START = time.time()
            for i in range(len(TARGET_POS)):

                #### Step the simulation ###################################
                obs, reward, terminated, truncated, info = env.step(action)

                # For drone 0 (or loop through multiple if needed)
                actual_pos = obs[0][0:3]  # X, Y, Z
                actual_vel = obs[0][10:13]

                current_cell = world_to_cell(actual_pos)
                if current_cell == target_cell:
                    print(f"✅ Reached final target cell {target_cell} at timestep {i}")
                    # Just hold the final target position from now on
                    target_pos = np.hstack([TARGET_POS[-1, 0:2], INIT_XYZS[0,2]])
                    finish_status = 1
                    break

                # Fail if out of 4x4 grid bounds
                if not (0.0 <= actual_pos[0] <= 5.0 and 0.0 <= actual_pos[1] <= 5.0):
                    print(f"❌ Drone went out of bounds at timestep {i}: position {actual_pos}")
                    finish_status = 3
                    break
                    
                # If height is very low (near ground) AND velocity is very low (stopped), capturing crashing!!!!!
                if actual_pos[2] < 0.07 and np.linalg.norm(actual_vel) < 0.2:
                    print(f"🚨 Real crash detected at timestep {i}")
                    finish_status = 2
                    break

                target_pos = np.hstack([TARGET_POS[i, 0:2], INIT_XYZS[0,2]])  # Same as what you send to controller
                tracking_error = np.linalg.norm(actual_pos - target_pos)
                errors.append(tracking_error)
                total_error += tracking_error


                ### MPC planning
                if i + 20 <= len(TARGET_POS):
                    ref_window = TARGET_POS[i:i+20, 0:2]  # Only x, y
                else:
                    ref_window = TARGET_POS[i:, 0:2].tolist()
                    last_pos = TARGET_POS[-1][0:2]
                    while len(ref_window) < 20:
                        ref_window.append(last_pos)

                mpc = setup_mpc(model, ref_window)

                # Create current state dict for 2D model
                x0_template = model._x(0)
                x0_template['x'] = actual_pos[0]
                x0_template['y'] = actual_pos[1]
                x0_template['vx'] = actual_vel[0]
                x0_template['vy'] = actual_vel[1]

                mpc.x0 = x0_template
                mpc.set_initial_guess()

                # Run MPC
                u = mpc.make_step(x0_template)
                ax, ay = u.flatten()



                # ## option 1, converting acceleration to RPMs
                # def acc_to_rpm(ax, ay, az, mass=0.027, g=9.81, kf=3.16e-10, pwm2rpm_scale=0.2685, pwm2rpm_const=4070.3):
                #     """
                #     Convert acceleration command to collective RPMs (simplified).
                #     """
                #     # Total thrust required in Newtons
                #     thrust_z = mass * (az + g)

                #     # Convert thrust to total rotor RPMs (simplified collective thrust model)
                #     rpm = math.sqrt(thrust_z / (4 * kf))  # total thrust equally divided among 4 rotors
                #     rpm = pwm2rpm_scale * rpm + pwm2rpm_const

                #     return np.array([rpm, rpm, rpm, rpm])  # Equal RPMs for hover/move upward
                
                # action[0, :] = acc_to_rpm(ax, ay, az)

                ### option 2, tweak the target position and still use PID, Simple kinematic update
                lookahead = 20
                dt = env.CTRL_TIMESTEP
                actual_pos_2d = actual_pos[:2]   # Only x, y
                actual_vel_2d = actual_vel[:2]   # Only vx, vy

                predicted_pos = (
                    actual_pos_2d
                    + actual_vel_2d * dt * lookahead
                    + 0.5 * np.array([ax, ay]) * (dt * lookahead) ** 2
                )

                # Convert back to 3D by locking z
                target_pos = np.array([predicted_pos[0], predicted_pos[1], INIT_XYZS[0, 2]])

                print("1111")
                print(actual_pos)
                print(predicted_pos)
                print(target_pos)
                # Convert back to 3D by locking z
                target_pos = np.array([predicted_pos[0], predicted_pos[1], INIT_XYZS[0, 2]])
                #target_pos = predicted_pos  # Now it's from MPC prediction


                #### Compute control for the current way point #############

                action[0, :], _, _ = ctrl.computeControlFromState(
                                            control_timestep=env.CTRL_TIMESTEP,
                                            state=obs[0],
                                            target_pos=target_pos,               # Already includes [x, y, fixed z]
                                            target_rpy=INIT_RPYS[0, :]                 # Already a 1D array [roll, pitch, yaw]
                                        )

                #### Log the simulation ####################################
                logger.log(
                        drone=0,
                        timestamp=i/env.CTRL_FREQ,
                        state=obs[0],
                        control=np.hstack([
                            TARGET_POS[i, 0:2],          # ✅ use safe index
                            INIT_XYZS[0,2],
                            INIT_RPYS[0, :],
                            np.zeros(6)
                        ])
                )

                #### Printout ##############################################
                env.render()

                #### Sync the simulation ###################################
                # if gui:
                #     sync(i, START, env.CTRL_TIMESTEP)

            if finish_status == 1:
                avg_error = total_error / min(len(errors), int((duration_sec)*env.CTRL_FREQ))
                max_error = max(errors)
                print(f"\nTracking Error Summary:")
                print(f"Average error: {avg_error:.3f} meters")
                print(f"Max error: {max_error:.3f} meters")
            else:
                avg_error = None
                max_error = None


            #### Close the environment #################################
            env.close()

            #### Save the simulation results ###########################
            logger.save()
            #logger.save_as_csv("pid") # Optional CSV save

            #### Plot the simulation results ###########################
            # if plot:
            #     logger.plot()
            results.append({
            "obs_index": obs_idx,
            "target_index": target_idx,
            "target": target.tolist(),
            "status": finish_status,
            "avg_error": avg_error,
            "max_error": max_error,
            "timestep": len(errors)
            })
    with open("experiment_results_mpc_25wp_3step.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(description='Helix flight script using CtrlAviary and DSLPIDControl')
    parser.add_argument('--drone',              default=DEFAULT_DRONES,     type=DroneModel,    help='Drone model (default: CF2X)', metavar='', choices=DroneModel)
    parser.add_argument('--num_drones',         default=DEFAULT_NUM_DRONES,          type=int,           help='Number of drones (default: 3)', metavar='')
    parser.add_argument('--physics',            default=DEFAULT_PHYSICS,      type=Physics,       help='Physics updates (default: PYB)', metavar='', choices=Physics)
    parser.add_argument('--gui',                default=DEFAULT_GUI,       type=str2bool,      help='Whether to use PyBullet GUI (default: True)', metavar='')
    parser.add_argument('--record_video',       default=DEFAULT_RECORD_VISION,      type=str2bool,      help='Whether to record a video (default: False)', metavar='')
    parser.add_argument('--plot',               default=DEFAULT_PLOT,       type=str2bool,      help='Whether to plot the simulation results (default: True)', metavar='')
    parser.add_argument('--user_debug_gui',     default=DEFAULT_USER_DEBUG_GUI,      type=str2bool,      help='Whether to add debug lines and parameters to the GUI (default: False)', metavar='')
    parser.add_argument('--obstacles',          default=DEFAULT_OBSTACLES,       type=str2bool,      help='Whether to add obstacles to the environment (default: True)', metavar='')
    parser.add_argument('--simulation_freq_hz', default=DEFAULT_SIMULATION_FREQ_HZ,        type=int,           help='Simulation frequency in Hz (default: 240)', metavar='')
    parser.add_argument('--control_freq_hz',    default=DEFAULT_CONTROL_FREQ_HZ,         type=int,           help='Control frequency in Hz (default: 48)', metavar='')
    parser.add_argument('--duration_sec',       default=DEFAULT_DURATION_SEC,         type=int,           help='Duration of the simulation in seconds (default: 5)', metavar='')
    parser.add_argument('--output_folder',     default=DEFAULT_OUTPUT_FOLDER, type=str,           help='Folder where to save logs (default: "results")', metavar='')
    parser.add_argument('--colab',              default=DEFAULT_COLAB, type=bool,           help='Whether example is being run by a notebook (default: "False")', metavar='')
    ARGS = parser.parse_args()

    run(**vars(ARGS))