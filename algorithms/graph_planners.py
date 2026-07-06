"""
graph_planners.py -- A* (admissible Euclidean heuristic), Dijkstra (NetworkX),
and RRT* operating directly on the terrain grid (not the control-point encoding),
scored afterwards with the same evaluate_path_points metric as every other method.
"""
import heapq
import numpy as np
import networkx as nx

NEI8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
COLLISION_PENALTY = 5000.0


def _edge_cost(terrain, r0, c0, r1, c1):
    base = 0.5 * (terrain.cost[r0, c0] + terrain.cost[r1, c1])
    dist_factor = np.hypot(r1 - r0, c1 - c0)
    cost = base * dist_factor
    if terrain.obstacle[r1, c1]:
        cost += COLLISION_PENALTY
    return cost


def astar(terrain, start, goal):
    n = terrain.size
    start, goal = tuple(start), tuple(goal)
    open_heap = [(0, start)]
    g_score = {start: 0.0}
    came_from = {}
    visited = set()
    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current in visited:
            continue
        visited.add(current)
        if current == goal:
            break
        for dr, dc in NEI8:
            nr, nc = current[0] + dr, current[1] + dc
            if 0 <= nr < n and 0 <= nc < n:
                cost = _edge_cost(terrain, current[0], current[1], nr, nc)
                tentative = g_score[current] + cost
                if (nr, nc) not in g_score or tentative < g_score[(nr, nc)]:
                    g_score[(nr, nc)] = tentative
                    h = np.hypot(goal[0] - nr, goal[1] - nc) * terrain.cell_size_m / 100.0
                    heapq.heappush(open_heap, (tentative + h, (nr, nc)))
                    came_from[(nr, nc)] = current
    path = [goal]
    node = goal
    while node != start and node in came_from:
        node = came_from[node]
        path.append(node)
    path.reverse()
    return np.array(path, dtype=float), g_score.get(goal, np.inf), len(visited)


def dijkstra_path(terrain, start, goal, subsample=1):
    """Exact Dijkstra via NetworkX over an explicit 8-connected weighted digraph."""
    n = terrain.size
    G = nx.DiGraph()
    idx = lambda r, c: r * n + c
    for r in range(0, n, subsample):
        for c in range(0, n, subsample):
            for dr, dc in NEI8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    G.add_edge(idx(r, c), idx(nr, nc), weight=_edge_cost(terrain, r, c, nr, nc))
    s, g = tuple(start), tuple(goal)
    length, path_idx = nx.single_source_dijkstra(G, idx(*s), idx(*g))
    path = np.array([[p // n, p % n] for p in path_idx], dtype=float)
    return path, length, G.number_of_nodes()


def rrt_star(terrain, start, goal, seed=0, max_nodes=1200, step=8.0, rewire_radius=18.0, goal_bias=0.08):
    rng = np.random.default_rng(seed)
    n = terrain.size
    nodes = [np.array(start, dtype=float)]
    parent = [-1]
    cost = [0.0]

    def collision_free(a, b):
        steps = max(int(np.hypot(*(b - a)) / 2.0), 1)
        for k in range(steps + 1):
            p = a + (b - a) * k / steps
            r, c = int(round(p[0])), int(round(p[1]))
            if not (0 <= r < n and 0 <= c < n) or terrain.obstacle[r, c]:
                return False
        return True

    goal = np.array(goal, dtype=float)
    for _ in range(max_nodes):
        if rng.uniform(0, 1) < goal_bias:
            sample = goal
        else:
            sample = rng.uniform(0, n - 1, size=2)
        dists = [np.hypot(*(nd - sample)) for nd in nodes]
        nearest_idx = int(np.argmin(dists))
        nearest = nodes[nearest_idx]
        direction = sample - nearest
        dist = np.hypot(*direction)
        if dist < 1e-6:
            continue
        new_pt = nearest + direction / dist * min(step, dist)
        new_pt = np.clip(new_pt, 0, n - 1)
        if not collision_free(nearest, new_pt):
            continue
        near_idx = [i for i, nd in enumerate(nodes) if np.hypot(*(nd - new_pt)) <= rewire_radius]
        best_parent, best_cost = nearest_idx, cost[nearest_idx] + np.hypot(*(new_pt - nearest))
        for i in near_idx:
            c = cost[i] + np.hypot(*(new_pt - nodes[i]))
            if c < best_cost and collision_free(nodes[i], new_pt):
                best_parent, best_cost = i, c
        nodes.append(new_pt)
        parent.append(best_parent)
        cost.append(best_cost)
        new_idx = len(nodes) - 1
        for i in near_idx:
            c = cost[new_idx] + np.hypot(*(nodes[i] - new_pt))
            if c < cost[i] and collision_free(new_pt, nodes[i]):
                parent[i] = new_idx
                cost[i] = c
        if np.hypot(*(new_pt - goal)) < step:
            nodes.append(goal)
            parent.append(new_idx)
            cost.append(cost[new_idx] + np.hypot(*(goal - new_pt)))
            break

    goal_idx = len(nodes) - 1
    if np.hypot(*(nodes[goal_idx] - goal)) > step * 1.5:
        dists = [np.hypot(*(nd - goal)) for nd in nodes]
        goal_idx = int(np.argmin(dists))
    path = []
    node = goal_idx
    while node != -1:
        path.append(nodes[node])
        node = parent[node]
    path.reverse()
    return np.array(path), cost[goal_idx], len(nodes)
