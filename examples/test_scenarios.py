import numpy as np
from trajectory_planner.obstacle import Obstacle

Z_HEIGHT = 0.2  # constant flight altitude

DENSE_OBSTACLES = [
    Obstacle("small", (2, 2)), Obstacle("small", (3, 14)), Obstacle("small", (5, 7)),
    Obstacle("small", (6, 1)), Obstacle("small", (7, 18)), Obstacle("small", (8, 10)),
    Obstacle("small", (9, 5)), Obstacle("small", (10, 15)), Obstacle("small", (11, 3)),
    Obstacle("small", (12, 8)), Obstacle("small", (13, 6)), Obstacle("small", (14, 12)),
    Obstacle("small", (15, 1)), Obstacle("small", (16, 17)), Obstacle("small", (17, 4)),
    Obstacle("small", (18, 9)), Obstacle("small", (1, 11)), Obstacle("small", (4, 13)),
    Obstacle("small", (7, 2)), Obstacle("small", (9, 9)), Obstacle("small", (13, 13)),
    Obstacle("small", (15, 15)), Obstacle("small", (2, 18)), Obstacle("small", (11, 11)),
    Obstacle("small", (17, 6)), Obstacle("small", (18, 18)),

    # Obstacle("big", (0, 0)), Obstacle("big", (4, 5)), Obstacle("big", (6, 14)),
    Obstacle("big", (8, 4)), Obstacle("big", (9, 17)), Obstacle("big", (10, 0)),
    Obstacle("big", (11, 14)), Obstacle("big", (12, 2)), Obstacle("big", (14, 7)),
    Obstacle("big", (16, 10)), Obstacle("big", (17, 19)), Obstacle("big", (1, 4)),
    Obstacle("big", (3, 17)), Obstacle("big", (5, 11)), Obstacle("big", (7, 6)),
    # Obstacle("big", (10, 10)), Obstacle("big", (13, 1)), Obstacle("big", (15, 9)),
    # Obstacle("big", (18, 3)), Obstacle("big", (19, 12)), Obstacle("big", (2, 9)),
    # Obstacle("big", (6, 6)), Obstacle("big", (8, 16)), Obstacle("big", (11, 17)),
    # Obstacle("big", (19, 19))
]


test_scenarios_2 = [
    np.array([3.8, 3.8, Z_HEIGHT]),  # top right
    np.array([3.6, 2.4, Z_HEIGHT]),  # upper mid
    np.array([3.4, 1.8, Z_HEIGHT]),
    np.array([3.2, 0.6, Z_HEIGHT]),
    np.array([2.8, 3.6, Z_HEIGHT]),
    np.array([2.6, 2.6, Z_HEIGHT]),
    np.array([2.4, 1.4, Z_HEIGHT]),
    np.array([2.2, 0.8, Z_HEIGHT]),
    np.array([2.0, 3.0, Z_HEIGHT]),
    np.array([1.8, 3.8, Z_HEIGHT]),
    np.array([1.6, 2.8, Z_HEIGHT]),
    np.array([1.4, 1.8, Z_HEIGHT]),
    np.array([1.2, 3.2, Z_HEIGHT]),
    np.array([0.8, 3.6, Z_HEIGHT]),
    np.array([0.6, 2.4, Z_HEIGHT]),
    np.array([0.4, 3.0, Z_HEIGHT]),
    np.array([3.8, 0.2, Z_HEIGHT]),  # far right
    np.array([3.6, 0.4, Z_HEIGHT]),
    np.array([3.2, 3.2, Z_HEIGHT]),
    np.array([2.8, 2.0, Z_HEIGHT])
]


# test_scenarios = [
#     {
#         "name": "T1_NoObstacles",
#         "target": np.array([4.0, 4.0, H]),
#         "obstacles": []
#     },
#     {
#         "name": "T1_2Obstacles",
#         "target": np.array([4.0, 4.0, H]),
#         "obstacles": [
#             Obstacle(type_="small", base_cell=(9, 9)),
#             Obstacle(type_="small", base_cell=(7, 4))
#         ]
#     },
#     {
#         "name": "T1_5Obstacles",
#         "target": np.array([4.0, 4.0, H]),
#         "obstacles": [
#             Obstacle(type_="small", base_cell=(5, 5)),
#             Obstacle(type_="small", base_cell=(6, 6)),
#             Obstacle(type_="small", base_cell=(7, 7)),
#             Obstacle(type_="small", base_cell=(8, 8)),
#             Obstacle(type_="big", base_cell=(10, 10))
#         ]
#     },
#     {
#         "name": "T2_NoObstacles",
#         "target": np.array([0.0, 4.0, H]),
#         "obstacles": []
#     },
#     {
#         "name": "T2_2Obstacles",
#         "target": np.array([0.0, 4.0, H]),
#         "obstacles": [
#             Obstacle(type_="small", base_cell=(0, 15)),
#             Obstacle(type_="small", base_cell=(2, 13))
#         ]
#     },
#     {
#         "name": "T2_5Obstacles",
#         "target": np.array([0.0, 4.0, H]),
#         "obstacles": [
#             Obstacle(type_="small", base_cell=(2, 10)),
#             Obstacle(type_="small", base_cell=(2, 11)),
#             Obstacle(type_="small", base_cell=(1, 12)),
#             Obstacle(type_="small", base_cell=(0, 13)),
#             Obstacle(type_="big", base_cell=(0, 15))
#         ]
#     },
#     {
#         "name": "T3_NoObstacles",
#         "target": np.array([4.0, 0.0, H]),
#         "obstacles": []
#     },
#     {
#         "name": "T3_2Obstacles",
#         "target": np.array([4.0, 0.0, H]),
#         "obstacles": [
#             Obstacle(type_="small", base_cell=(15, 0)),
#             Obstacle(type_="small", base_cell=(13, 2))
#         ]
#     },
#     {
#         "name": "T3_5Obstacles",
#         "target": np.array([4.0, 0.0, H]),
#         "obstacles": [
#             Obstacle(type_="small", base_cell=(10, 2)),
#             Obstacle(type_="small", base_cell=(11, 2)),
#             Obstacle(type_="small", base_cell=(12, 1)),
#             Obstacle(type_="small", base_cell=(13, 0)),
#             Obstacle(type_="big", base_cell=(15, 0))
#         ]
#     },
#     {
#     "name": "T3_5Obstacles_Scattered",
#     "target": np.array([4.0, 0.0, H]),
#     "obstacles": [
#         Obstacle(type_="small", base_cell=(6, 2)),
#         Obstacle(type_="small", base_cell=(10, 1)),
#         Obstacle(type_="small", base_cell=(12, 3)),
#         Obstacle(type_="small", base_cell=(14, 1)),
#         Obstacle(type_="big", base_cell=(8, 0))
#     ]
#     }
# ]
