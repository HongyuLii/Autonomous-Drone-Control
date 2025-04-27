import numpy as np
from collections import deque

CELL_SIZE = 0.2
Z_HEIGHT = 0.1
X_MIN, X_MAX = -1, 4
Y_MIN, Y_MAX = -1, 5

def build_grid(obstacle_cells=None):
    """
    Build a 2D grid and place obstacles.
    
    obstacle_cells: list of tuples (i, j, width_in_cells, height_in_cells)
    """
    x_range = np.arange(X_MIN, X_MAX + CELL_SIZE, CELL_SIZE)
    y_range = np.arange(Y_MIN, Y_MAX + CELL_SIZE, CELL_SIZE)
    grid = np.zeros((len(x_range), len(y_range)), dtype=int)

    if obstacle_cells:
        for (i, j, w, h) in obstacle_cells:
            for di in range(w):
                for dj in range(h):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < grid.shape[0] and 0 <= nj < grid.shape[1]:
                        grid[ni, nj] = 1  # Mark all covered cells as obstacles

    return grid, x_range, y_range


def world_to_cell(pos):
    i = int((pos[0] - X_MIN) / CELL_SIZE)
    j = int((pos[1] - Y_MIN) / CELL_SIZE)
    return i, j

def cell_to_world(i, j, z=Z_HEIGHT):
    x = X_MIN + i * CELL_SIZE + CELL_SIZE / 2
    y = Y_MIN + j * CELL_SIZE + CELL_SIZE / 2
    return np.array([x, y, z])

def bfs(grid, start_cell, goal_cell):
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                  (-1, -1), (-1, 1), (1, -1), (1, 1)]
    visited = set()
    queue = deque([(start_cell, [])])
    while queue:
        (i, j), path = queue.popleft()
        if (i, j) == goal_cell:
            return path + [(i, j)]
        if (i, j) in visited:
            continue
        visited.add((i, j))
        for di, dj in directions:
            ni, nj = i + di, j + dj
            if 0 <= ni < grid.shape[0] and 0 <= nj < grid.shape[1]:
                if grid[ni, nj] == 0:  # Free space
                    queue.append(((ni, nj), path + [(i, j)]))
    return []

def interpolate_path(path, num_points):
    world_pts = [cell_to_world(i, j) for (i, j) in path]
    distances = [np.linalg.norm(world_pts[i+1] - world_pts[i]) for i in range(len(world_pts)-1)]
    total_dist = sum(distances)
    
    interp_traj = []
    for i in range(len(world_pts) - 1):
        p0, p1 = world_pts[i], world_pts[i + 1]
        segment_ratio = distances[i] / total_dist
        n_interp = max(2, int(round(num_points * segment_ratio)))
        for alpha in np.linspace(0, 1, n_interp, endpoint=False):
            interp_traj.append((1 - alpha) * p0 + alpha * p1)
    interp_traj.append(world_pts[-1])
    return np.array(interp_traj[:num_points])  # clamp

def generate_trajectory(start_world, goal_world, num_points, obstacle_cells=None):
    grid, _, _ = build_grid(obstacle_cells)
    start_cell = world_to_cell(start_world)
    goal_cell = world_to_cell(goal_world)
    path = bfs(grid, start_cell, goal_cell)
    if not path:
        raise ValueError("No path found!")
    return interpolate_path(path, num_points)
