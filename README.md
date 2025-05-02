# drone_control

## Goals
We want to evaluate different control algorithms on the following metrics: 
1. tracking error
2. response time 
3. deviation from optimal trajectory
4. stability
5. error recovery

## Description
We seek to compare different control algorithms. We will use baseline drone control methods that are not learning based and then compare them to learning based approaches. 

We will test the following algorithms: 
1. PID
2. Other non learning baseline ones
3. RL PPO
4. RL DQN


## Notes about the RL setup
There is a custom training environment that trains a drone to follow a trajectory. This environment has certain key features that make it useful for RL dronet training. 

**1 Custom interpolated waypoint integration** The training environment supports a continuous stream of waypoints. Training is set up as a per waypoint task, where the RL agent receives a reward for reaching a new waypoint. IMPORTANT, in the env the threshold for successful waypoint reaching must be set to take into account the density of waypoints. 

```python 
sparse_wps = np.array(
    [
        [0.0, 0.0, 0.1],  # start
        [0.0, 0.0, 1.0],  # lift off
        [1.0, 0.0, 1.0],
        [2.0, 0.0, 1.0],
        [3.0, 0.0, 1.0],
    ]
)

"""
[[0.         0.         0.        ]
 [0.         0.         0.1025641 ]
 [0.         0.         0.20512821]
 [0.         0.         0.30769231]
 [0.         0.         0.41025641]
 [0.         0.         0.51282051]
 [0.         0.         0.61538462]
 [0.         0.         0.71794872]
 [0.         0.         0.82051282]
 [0.         0.         0.92307692]]
"""


def interpolate(waypoints, resolution=0.1):
    dists = np.cumsum(
        [0] + [np.linalg.norm(waypoints[i + 1] - waypoints[i]) for i in range(len(waypoints) - 1)]
    )
    total_dist = dists[-1]
    num_points = int(total_dist / resolution)
    interp_fn = interp1d(dists, waypoints, axis=0, kind="linear")
    return interp_fn(np.linspace(0, total_dist, num_points))
```


**2 Custom reward function** This env uses a reward function that modifies reward carefully to achieve desired behavior. The reward function applies positive and negative reward scaling.

```python 
    def _computeReward(self):
        """Computes the current reward value.

        We have an interpolated trajectory so we want to compute the reward based off of progression along it

        Only allow one reward for a waypoint. This means that the drone won't get rewarded for hanging out at a waypoint without moving.

        NOTE
        Add penalities for idleness, hanging around previous locations for too long
            - add very low exp increasing penalty for idleness --> don't penalize random idleness early on but more later
            - add penalty for staying too close to the previous waypoint --> we want to encourage the drone to advance to the next wps

        Returns
        -------
        float
            The reward.

        """

        state = self._getDroneStateVector(0)
        target = self.waypoints[self.current_wp_idx]
        previous_wp = self.waypoints[max(0, self.current_wp_idx - 1)]

        # print(f"DEBUG [COMPUTE_REWARD]: position: {state[0:3]}, target: {target}")

        # base reward computed from distance to the target waypoint. Don't allow negative returns
        ret = (
            max(0, np.linalg.norm(target - state[0:3])**2)
            * self.wp_reward_scale[self.current_wp_idx]
        )  # multiply by the scaling parameter

        # change the scaling param
        self.wp_reward_scale[self.current_wp_idx] *= 0.9

        # Scale if too close to previous waypoint
        if np.linalg.norm(previous_wp - state[0:3]) > np.linalg.norm(target - state[0:3]):
            ret *= 0.9

        # we want to incentivize the drone to take off
        if not self.reached_altitude and state[3] >= 0.95:
            ret += 1.0
            self.reached_altitude = True  # only do once

        # we scale the reward by some constant for each successive waypoint that is reached.

        # if we are at the final waypoint we want to give more reward
        if self.current_wp_idx == len(self.waypoints) - 1:
            if np.linalg.norm(state[0:3] - self.waypoints[-1]) < self.wp_threshold:
                ret *= 2.0

        return ret
```

## Experimental setup
1. Start the drone at a fixed point each time and follow a precomputed trajectory
2. Each time a controller successfully finished a "course" we increase the difficulty by adding obstacles, making the trajectory more complicated or simulating wind and noise
3. We measure the key metrics and log to compare 


## PID teacher forcing 

PID RPMS action space 4d vector for each motor --> 1 RPM per motor? 

