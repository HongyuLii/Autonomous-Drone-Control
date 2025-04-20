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


## Experimental setup
1. Start the drone at a fixed point each time and follow a precomputed trajectory
2. Each time a controller successfully finished a "course" we increase the difficulty by adding obstacles, making the trajectory more complicated or simulating wind and noise
3. We measure the key metrics and log to compare 
