# Procedural Maze Solver — Dueling Double DQN

A reinforcement learning agent built in Python with **PyTorch** and **PyGame** (`MazeDuellingNetwork` + `game_engine.Engine`) to navigate procedurally generated `21×21` depth-first search (DFS) mazes from `(1, 1)` to `(19, 19)`.

---

## Architecture & Environment

* **Grid & Horizon:** Procedural DFS maze with `grid_size=10` (`grid_num_size=21`), `limit=4` (`max_steps = 400`), starting at `(1, 1)` and aiming for `(grid_num_size - 2, grid_num_size - 2)` (`(19, 19)`).
* **4-Channel State (`get_state()`):**
  1. `grid` — binary wall/path map (`0` = open path, `1` = wall).
  2. `player_layer` — binary current player position (`1` at player cell).
  3. `visited_norm` — visit frequency normalized via `np.clip(self.visited_layer / 10.0, 0.0, 1.0)`.
  4. `goal_layer` — binary target indicator (`1` at `(19, 19)`).
* **Network (`MazeDuellingNetwork`):** Three `3×3` `Conv2d` layers (`4 -> 32 -> 64 -> 64`, `padding=1`, `ReLU`) flattened to `64 * grid_num_size * grid_num_size` (`28,224` on `21×21`), split into dueling value `V(s)` and mean-centered advantage `A(s, a)` streams.
* **Action Space & Masking:** Actions `0` (left), `1` (right), `2` (up), `3` (down), and `4` (no-op). Blocked walls are masked with `-1e9`, and immediate reversals (`self.opposite[self.last_action]`) can be masked when multiple open exits exist.

---

## Reward Shaping

* **Base step cost:** `-0.05`
* **New cell (`was_unvisited`):** `+0.40`
* **Repeat visits (`visits > 0`):** `-0.75 - 0.75 * (visits - 1)`, clamped at `-4.0`
* **Timeout (`curr_steps > max_steps`):** `-1.0` (`done = True`)
* **Goal reached (`(19, 19)`):** `+25.0` (`done = True`)

---

## Training & Evaluation Pipeline

* **Replay Buffer:** `deque(maxlen=250000)` collecting `256` transitions per outer step, sampled in batches of `64`.
* **Target & Policy Updates:** Double DQN action selection with `policy_model` and target evaluation with `target_model`, using `F.smooth_l1_loss`, `Adam` (`lr=3e-5`), gradient norm clipping (`grad_clip=1.0`), `gamma=0.99`, and periodic target network synchronization.
* **Checkpoint Selection (`evaluate_policy`):** Evaluates across procedural `21×21` mazes (`model_playing=True`) with small tie-breaking jitter (`jitter_std=0.02`), tracking both `solve_rate` and `avg_steps` so `Best_player.pth` saves only when `solve_rate` improves or ties with lower `avg_steps`.

---

## Project Layout

```text
.
├── game_engine.py     # DFS maze generator, PyGame renderer, step/reward logic, action mask
├── duelling_model.py  # 4-channel CNN Dueling DQN architecture
└── train.py           # Replay rollout collector, Double DQN updater, evaluation & checkpointing
