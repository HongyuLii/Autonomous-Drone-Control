import pybullet as p

from gym_pybullet_drones.utils.utils import sync, str2bool
from trajectory_planner.bfs import cell_to_world


class Obstacle:
    def __init__(self, type_, base_cell):
        self.type = type_
        self.base_cell = base_cell

        if self.type == "small":
            self.size = (1, 1)
            self.urdf = "cube_small.urdf"
            self.scale = 4.0  # Scale up to 0.2m
        elif self.type == "big":
            self.size = (2, 2)
            self.urdf = "cube_small.urdf"
            self.scale = 8.0  # Scale up to 0.4m (2 cells)
        else:
            raise ValueError(f"Unknown obstacle type: {self.type}")

    def occupy_cells(self):
        i, j = self.base_cell
        w, h = self.size
        return [(i + di, j + dj) for di in range(w) for dj in range(h)]

    def spawn_in_sim(self, env):

        i, j = self.base_cell
        w, h = self.size

        # Compute the center of the obstacle (middle of occupied cells)
        center_i = i + (w - 1) / 2
        center_j = j + (h - 1) / 2

        pos = cell_to_world(center_i, center_j)

        obstacle_id = p.loadURDF(
            self.urdf,
            [pos[0], pos[1], 0.2],  # z=0.1
            p.getQuaternionFromEuler([0, 0, 0]),
            globalScaling=self.scale,
            physicsClientId=env.getPyBulletClient(),
        )

        p.changeVisualShape(
            objectUniqueId=obstacle_id,
            linkIndex=-1,
            rgbaColor=[1, 0, 0, 1],  # red, fully opaque
            physicsClientId=env.getPyBulletClient(),
        )
        # print(f"[SPAWN] Obstacle ID: {obstacle_id}")
        return obstacle_id
