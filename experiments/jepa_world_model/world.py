"""GridWorld environment for the JEPA latent world-model experiment (123_jepa_world_model).

8x8 grid, 4 fixed maze layouts (all free cells connected), 4 actions
(0=up, 1=down, 2=left, 3=right).  Collision with a wall/border keeps the agent
in place.  Deterministic dynamics (optional slip is implemented but off by
default).

Observation: flattened (C, 8, 8) binary/float grid:
  channel 0: agent one-hot
  channel 1: goal one-hot
  channel 2: walls (1 where wall)
  if distractor=True:
    channel 3: Uniform(0,1) noise on every cell, resampled each step
    channel 4: one-hot of a random "fake goal" cell (free cell), resampled each step
The distractor channels do not influence dynamics or reward and are useless
for planning.  obs_dim = 3*64 = 192 (clean) or 5*64 = 320 (distractor).
"""
from collections import deque

import numpy as np

H = W = 8
N_ACTIONS = 4
# 0=up, 1=down, 2=left, 3=right
ACTION_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES = ["up", "down", "left", "right"]

LAYOUT_STRINGS = [
    [
        "........",
        "........",
        "...##...",
        "...##...",
        "........",
        "..#.....",
        "..#.....",
        "........",
    ],
    [
        "........",
        "........",
        "..#..#..",
        "..#..#..",
        "........",
        "...##...",
        "........",
        "........",
    ],
    [
        "........",
        ".##.....",
        "........",
        "....##..",
        "........",
        "........",
        ".....##.",
        "........",
    ],
    [
        "........",
        "...#....",
        "...#....",
        "........",
        "#.....#.",
        "........",
        "...#....",
        "........",
    ],
]


def _parse_layout(strings):
    return np.array([[1.0 if c == "#" else 0.0 for c in row] for row in strings], dtype=np.float32)


LAYOUTS = [_parse_layout(s) for s in LAYOUT_STRINGS]


def free_cells_of(walls):
    return [(r, c) for r in range(H) for c in range(W) if walls[r, c] == 0.0]


FREE_CELLS = [free_cells_of(w) for w in LAYOUTS]


def is_connected(walls):
    free = free_cells_of(walls)
    start = free[0]
    seen = {start}
    dq = deque([start])
    while dq:
        r, c = dq.popleft()
        for dr, dc in ACTION_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and walls[nr, nc] == 0.0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                dq.append((nr, nc))
    return len(seen) == len(free)


for _i, _w in enumerate(LAYOUTS):
    if not is_connected(_w):
        raise RuntimeError(f"layout {_i} is not connected")


def bfs_dist(walls, start, goal):
    """Shortest-path length in steps on the 4-neighbour grid (None if unreachable)."""
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if start == goal:
        return 0
    dist = {start: 0}
    dq = deque([start])
    while dq:
        r, c = dq.popleft()
        for dr, dc in ACTION_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and walls[nr, nc] == 0.0 and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                if (nr, nc) == goal:
                    return dist[(nr, nc)]
                dq.append((nr, nc))
    return None


def bfs_path(walls, start, goal):
    """One shortest path (list of actions) from start to goal, or None."""
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    prev = {start: (None, None)}
    dq = deque([start])
    while dq:
        r, c = dq.popleft()
        if (r, c) == goal:
            break
        for a, (dr, dc) in enumerate(ACTION_DELTAS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and walls[nr, nc] == 0.0 and (nr, nc) not in prev:
                prev[(nr, nc)] = ((r, c), a)
                dq.append((nr, nc))
    if goal not in prev:
        return None
    actions = []
    cur = goal
    while prev[cur][0] is not None:
        p, a = prev[cur]
        actions.append(a)
        cur = p
    return actions[::-1]


def obs_channels(distractor):
    return 5 if distractor else 3


def obs_dim_of(distractor):
    return obs_channels(distractor) * H * W


class GridWorld:
    def __init__(self, distractor=False, layout_idx=0, seed=0):
        self.distractor = bool(distractor)
        self.layout_idx = layout_idx
        self.walls = LAYOUTS[layout_idx]
        self.free_cells = FREE_CELLS[layout_idx]
        self.obs_dim = obs_dim_of(distractor)
        self.base_seed = int(seed)
        self.rng = np.random.default_rng(int(seed))
        self.agent = (0, 0)
        self.goal = (1, 1)
        self.distractor_state = None
        self.reset(layout_idx)

    def _sample_distractor(self):
        noise = self.rng.random(H * W, dtype=np.float32)
        fake = np.zeros(H * W, dtype=np.float32)
        idx = int(self.rng.integers(len(self.free_cells)))
        r, c = self.free_cells[idx]
        fake[r * W + c] = 1.0
        return noise, fake

    def reset(self, layout_idx=None, start=None, goal=None, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        if layout_idx is not None:
            self.layout_idx = int(layout_idx)
            self.walls = LAYOUTS[self.layout_idx]
            self.free_cells = FREE_CELLS[self.layout_idx]
        if start is None:
            idx = int(self.rng.integers(len(self.free_cells)))
            start = self.free_cells[idx]
        if goal is None:
            while True:
                idx = int(self.rng.integers(len(self.free_cells)))
                goal = self.free_cells[idx]
                if tuple(goal) != tuple(start):
                    break
        self.agent = (int(start[0]), int(start[1]))
        self.goal = (int(goal[0]), int(goal[1]))
        if self.distractor:
            self.distractor_state = self._sample_distractor()
        else:
            self.distractor_state = None

    def _build_obs(self, agent, goal, neutral_distractor=False):
        ch = np.zeros((obs_channels(self.distractor), H, W), dtype=np.float32)
        ch[0, agent[0], agent[1]] = 1.0
        ch[1, goal[0], goal[1]] = 1.0
        ch[2] = self.walls
        if self.distractor:
            if neutral_distractor or self.distractor_state is None:
                ch[3] = 0.5
                # channel 4 (fake goal) stays zero
            else:
                noise, fake = self.distractor_state
                ch[3] = noise.reshape(H, W)
                ch[4] = fake.reshape(H, W)
        return ch.reshape(-1)

    def get_obs(self):
        return self._build_obs(self.agent, self.goal, neutral_distractor=False)

    def goal_obs(self):
        """Observation of the state where the agent stands on the goal (neutral distractors)."""
        return self._build_obs(self.goal, self.goal, neutral_distractor=True)

    def step(self, action):
        a = int(action)
        dr, dc = ACTION_DELTAS[a]
        r, c = self.agent
        nr, nc = r + dr, c + dc
        if 0 <= nr < H and 0 <= nc < W and self.walls[nr, nc] == 0.0:
            self.agent = (nr, nc)
        if self.distractor:
            self.distractor_state = self._sample_distractor()
        done = self.agent == self.goal
        return self.get_obs(), done

    def clone_reset(self, layout_idx, start, goal, seed=None):
        self.reset(layout_idx=layout_idx, start=start, goal=goal, seed=seed)


def generate_dataset(n_episodes, T, seed, distractor=False):
    """Random-action trajectories.  Trajectory randomness depends only on `seed`
    and `n_episodes`/`T`, so clean and distractor datasets share identical
    layout/start/goal/action sequences; only the observation channels differ."""
    traj_rng = np.random.default_rng(int(seed))
    obs_dim = obs_dim_of(distractor)
    n_layouts = len(LAYOUTS)
    obs = np.empty((n_episodes, T + 1, obs_dim), dtype=np.float32)
    actions = np.empty((n_episodes, T), dtype=np.int64)
    agent_pos = np.empty((n_episodes, T + 1, 2), dtype=np.int16)
    goal_pos = np.empty((n_episodes, 2), dtype=np.int16)
    layout_idx_arr = np.empty((n_episodes,), dtype=np.int16)

    for i in range(n_episodes):
        l = int(traj_rng.integers(n_layouts))
        free = FREE_CELLS[l]
        n_free = len(free)
        s_idx = int(traj_rng.integers(n_free))
        g_idx = int(traj_rng.integers(n_free - 1))
        if g_idx >= s_idx:
            g_idx += 1
        start = free[s_idx]
        goal = free[g_idx]
        # independent noise stream per episode -> only used when distractor=True
        env = GridWorld(distractor=distractor, layout_idx=l, seed=int(traj_rng.integers(2**31 - 1)))
        env.reset(layout_idx=l, start=start, goal=goal)
        obs[i, 0] = env.get_obs()
        agent_pos[i, 0] = env.agent
        goal_pos[i] = goal
        layout_idx_arr[i] = l
        for t in range(T):
            a = int(traj_rng.integers(N_ACTIONS))
            actions[i, t] = a
            o, _ = env.step(a)
            obs[i, t + 1] = o
            agent_pos[i, t + 1] = env.agent
    return {
        "obs": obs,
        "actions": actions,
        "agent_pos": agent_pos,
        "goal_pos": goal_pos,
        "layout_idx": layout_idx_arr,
        "T": T,
        "distractor": bool(distractor),
        "seed": int(seed),
    }


def sample_planning_episodes(n_episodes, seed, min_shortest=4, max_limit=48):
    """Held-out start/goal/layout triples for planning evaluation."""
    rng = np.random.default_rng(int(seed))
    episodes = []
    seen = set()
    attempts = 0
    while len(episodes) < n_episodes:
        attempts += 1
        if attempts > 200000:
            raise RuntimeError("could not sample enough planning episodes")
        l = int(rng.integers(len(LAYOUTS)))
        free = FREE_CELLS[l]
        n_free = len(free)
        s_idx = int(rng.integers(n_free))
        g_idx = int(rng.integers(n_free - 1))
        if g_idx >= s_idx:
            g_idx += 1
        start = free[s_idx]
        goal = free[g_idx]
        key = (l, start, goal)
        if key in seen:
            continue
        d = bfs_dist(LAYOUTS[l], start, goal)
        if d is None or d < min_shortest:
            continue
        seen.add(key)
        episodes.append({
            "layout_idx": l,
            "start": [int(start[0]), int(start[1])],
            "goal": [int(goal[0]), int(goal[1])],
            "shortest": int(d),
            "limit": int(min(2 * d, max_limit)),
        })
    return episodes


if __name__ == "__main__":
    ds = generate_dataset(4, 24, seed=1, distractor=True)
    print(ds["obs"].shape, ds["actions"].shape, ds["obs"].max(), ds["obs"].min())
    eps = sample_planning_episodes(3, seed=7)
    print(eps)
