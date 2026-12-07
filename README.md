# Q-learning tutorial

A small, dependency-free walkthrough of tabular Q-learning. An agent starts in
the bottom-left corner of a 10x10 maze and learns, by trial and error, the
shortest path to the goal in the top-right.

```
......#..G
.####.#.##
.#....#...
.#.####.#.
.#......#.
.######.#.
......#.#.
####..#.#.
...#......
S.....###.
```

## Running it

```sh
uv run q_learning.py
# or, with any Python 3.10+
python q_learning.py
```

The script walks through Q-learning in 8 steps, printing what each one does:

1. **States**: every open square in the maze is a state.
2. **Actions**: up, right, down and left, plus the `step` function that applies them.
3. **Q-table**: one value per (state, action) pair, all starting at 0.
4. **Epsilon-greedy**: explore randomly some of the time, otherwise pick the best known action.
5. **Learning**: the Q-learning update for a single step.
6. **Episodes**: choose, step and learn until the goal is reached.
7. **Training**: run many episodes while slowly reducing exploration.
8. **Result**: follow the learned policy and draw the route on the maze.

## Rewards

| Event              | Reward |
| ------------------ | ------ |
| Reaching the goal  | +1.0   |
| Any other step     | -0.01  |

The small step penalty is what pushes the agent toward the *shortest* route
rather than just any route.

## Tweaking

The maze layout and all hyperparameters (`ALPHA`, `GAMMA`, `EPISODES`, the
epsilon schedule, ...) are defined at the top of `q_learning.py`. Edit the
`MAZE` strings to try your own layout. Just keep exactly one `S` and one `G`.
