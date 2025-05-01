import numpy as np
from collections import deque

CELL_SIZE = 0.2
Z_HEIGHT = 0.15
X_MIN, X_MAX = 0, 4
Y_MIN, Y_MAX = 0, 4

def build_grid(obstacles=None):
    x_range = np.arange(X_MIN, X_MAX + CELL_SIZE, CELL_SIZE)
    y_range = np.arange(Y_MIN, Y_MAX + CELL_SIZE, CELL_SIZE)
    grid = np.zeros((len(x_range), len(y_range)), dtype=int)
    
    if obstacles:
        for obs in obstacles:
            for (i, j) in obs.occupy_cells():
                if 0 <= i < grid.shape[0] and 0 <= j < grid.shape[1]:
                    grid[i, j] = 1  # Mark as obstacle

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

            # Check bounds
            if 0 <= ni < grid.shape[0] and 0 <= nj < grid.shape[1]:

                # Skip if obstacle
                if grid[ni, nj] == 1:
                    continue

                # Extra check for diagonals: avoid cutting through obstacle corners
                if abs(di) == 1 and abs(dj) == 1:
                    if grid[i + di, j] == 1 or grid[i, j + dj] == 1:
                        continue

                queue.append(((ni, nj), path + [(i, j)]))
    return []


def interpolate_path(path, num_points, grid):
    world_pts = [cell_to_world(i, j) for (i, j) in path]
    distances = [np.linalg.norm(world_pts[i+1] - world_pts[i]) for i in range(len(world_pts)-1)]
    total_dist = sum(distances)
    
    valid_pts = []
    for i in range(len(world_pts) - 1):
        p0, p1 = world_pts[i], world_pts[i + 1]
        segment_ratio = distances[i] / total_dist
        n_interp = max(2, int(round(num_points * segment_ratio)))
        for alpha in np.linspace(0, 1, n_interp, endpoint=False):
            pt = (1 - alpha) * p0 + alpha * p1
            cell = world_to_cell(pt)
            if 0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1] and grid[cell] == 0:
                valid_pts.append(pt)
            else:
                break
    valid_pts.append(world_pts[-1])

    # 🌀 Resample to exactly num_points
    if len(valid_pts) >= 2:
        total_dist = sum(np.linalg.norm(valid_pts[i+1] - valid_pts[i]) for i in range(len(valid_pts)-1))
        cumulative = [0.0]
        for i in range(1, len(valid_pts)):
            cumulative.append(cumulative[-1] + np.linalg.norm(valid_pts[i] - valid_pts[i-1]))
        cumulative = np.array(cumulative) / cumulative[-1]

        interp_traj = []
        for alpha in np.linspace(0, 1, num_points):
            idx = np.searchsorted(cumulative, alpha) - 1
            idx = min(max(idx, 0), len(valid_pts) - 2)
            t = (alpha - cumulative[idx]) / (cumulative[idx+1] - cumulative[idx])
            pt = (1 - t) * valid_pts[idx] + t * valid_pts[idx + 1]
            interp_traj.append(pt)
        return np.array(interp_traj)
    else:
        raise ValueError("Not enough valid points to interpolate.")

# def interpolate_path(path, num_points):
#     world_pts = [cell_to_world(i, j) for (i, j) in path]
#     distances = [np.linalg.norm(world_pts[i+1] - world_pts[i]) for i in range(len(world_pts)-1)]
#     total_dist = sum(distances)
    
#     interp_traj = []
#     for i in range(len(world_pts) - 1):
#         p0, p1 = world_pts[i], world_pts[i + 1]
#         segment_ratio = distances[i] / total_dist
#         n_interp = max(2, int(round(num_points * segment_ratio)))
#         for alpha in np.linspace(0, 1, n_interp, endpoint=False):
#             interp_traj.append((1 - alpha) * p0 + alpha * p1)
#     interp_traj.append(world_pts[-1])
#     return np.array(interp_traj[:num_points])

def generate_trajectory(start_world, goal_world, num_points, obstacles=None):
    grid, _, _ = build_grid(obstacles)
    start_cell = world_to_cell(start_world)
    goal_cell = world_to_cell(goal_world)
    path = bfs(grid, start_cell, goal_cell)
    if not path:
        raise ValueError("No path found!")
    return interpolate_path(path, num_points, grid)
