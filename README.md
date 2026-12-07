# Q-Learning Tutorial

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)

A hands-on, dependency-free introduction to **tabular Q-learning**. An agent
starts in the corner of a maze knowing nothing, and learns the shortest path
to the goal purely through trial and error.

The whole thing is a single, readable Python file that builds the algorithm up
in eight small steps, printing what happens at each one.

```
Before training                     After training (18 steps)
┌──────────────────────────────┐    ┌──────────────────────────────┐
│ ·  ·  ·  ·  ·  · ███ ·  ·  G │    │ ·  ·  ·  ·  ·  · ███ →  →  G │
│ · ████████████ · ███ · ██████│    │ · ████████████ · ███ ↑ ██████│
│ · ███ ·  ·  ·  · ███ ·  ·  · │    │ · ███ ·  ·  ·  · ███ ↑  ·  · │
│ · ███ · ████████████ · ███ · │    │ · ███ · ████████████ ↑ ███ · │
│ · ███ ·  ·  ·  ·  ·  · ███ · │    │ · ███ ·  ·  ·  ·  ·  ↑ ███ · │
│ · ██████████████████ · ███ · │    │ · ██████████████████ ↑ ███ · │
│ ·  ·  ·  ·  ·  · ███ · ███ · │    │ ·  ·  ·  ·  ·  · ███ ↑ ███ · │
│████████████ ·  · ███ · ███ · │    │████████████ ·  · ███ ↑ ███ · │
│ ·  ·  · ███ ·  ·  ·  ·  ·  · │    │ ·  ·  · ███ ·  →  →  ↑  ·  · │
│ S  ·  ·  ·  ·  · █████████ · │    │ S  →  →  →  →  ↑ █████████ · │
└──────────────────────────────┘    └──────────────────────────────┘
S start   G goal   ███ wall   ↑→↓← learned route
```

## Contents

- [Quick start](#quick-start)
- [The eight steps](#the-eight-steps)
- [How it works](#how-it-works)
- [Configuration](#configuration)
- [Custom mazes](#custom-mazes)
- [Using it as a module](#using-it-as-a-module)
- [Project structure](#project-structure)

## Quick start

**Requirements:** Python 3.10 or newer. No third-party packages.

```sh
git clone https://github.com/hassanmoin980/q-learning-practice.git
cd q-learning-practice

uv run q_learning.py      # with uv
python q_learning.py      # or with plain Python
```

The run is seeded, so you'll see the same output every time:

```text
STEP 1: states
  start = (0, 9), goal = (9, 0), open squares = 63
┌──────────────────────────────┐
│ ·  ·  ·  ·  ·  · ███ ·  ·  G │
...
STEP 2: actions
  up from start: ((0, 8), -0.01, False)
  right from start: ((1, 9), -0.01, False)
  down from start: ((0, 9), -0.01, False)  (blocked, so it stays put)
  left from start: ((0, 9), -0.01, False)  (blocked, so it stays put)
  right from (8, 0) into the goal: ((9, 0), 1.0, True)
...
STEP 7: training
  episode   0  eps = 0.300  steps = 500
  episode  20  eps = 0.163  steps = 35
  episode  40  eps = 0.089  steps = 25
  episode  60  eps = 0.048  steps = 18
  ...
STEP 8: learned route
  18 steps
┌──────────────────────────────┐
│ ·  ·  ·  ·  ·  · ███ →  →  G │
...
```

In the first episode the agent wanders for the full 500-step limit without
finding the goal. Within about 60 episodes it has found the shortest route.

To train on a different maze, pass a maze file (see [Custom mazes](#custom-mazes)):

```sh
python q_learning.py mazes/winding.txt
```

> **Note:** the maze is drawn with Unicode box-drawing characters and arrows,
> so use a terminal font that includes them (any modern default does). When
> you run the script, output is switched to UTF-8 at startup, so piping or
> redirecting it to a file works on Windows too.

## The eight steps

| Step | Concept               | Code                     | What you'll see                                    |
| ---- | --------------------- | ------------------------ | -------------------------------------------------- |
| 1    | States                | `STATES`, `show()`       | Every open square becomes a state; the empty maze  |
| 2    | Actions & environment | `step()`                 | Moving, bumping into walls, reaching the goal      |
| 3    | Q-table               | `initialize_q_table()`   | One value per (state, action), all starting at 0   |
| 4    | Epsilon-greedy policy | `choose()`               | Exploring vs. exploiting what's been learned       |
| 5    | Q-learning update     | `learn()`                | How the goal's value spreads back through the maze |
| 6    | Episodes              | `run_episode()`          | Choose → step → learn, until the goal is reached   |
| 7    | Training              | `train()`                | Many episodes with exploration slowly turned down  |
| 8    | Results               | `best_route()`, `show()` | The learned route drawn on the maze with arrows    |

Each step is wrapped in a `# region` block in `main()`, so it folds neatly in
VS Code if you want to read through it one step at a time.

## How it works

### Environment

The maze is a grid of strings: `S` is the start, `G` is the goal and `#` is a
wall. The agent can move **up, right, down or left**. Moving into a wall or off
the edge leaves it where it was.

| Event             | Reward | Episode ends? |
| ----------------- | ------ | ------------- |
| Reaching the goal | `+1.0` | Yes           |
| Any other move    | `-0.01`| No            |

The small penalty on every move is what makes the agent prefer the *shortest*
route instead of any route that eventually gets there.

### The Q-table

The agent's entire knowledge is a table `Q[state][action]`: its current
estimate of how good it is to take `action` from `state`. It starts at all
zeros.

### Choosing actions (epsilon-greedy)

With probability ε the agent picks a random action (**explore**). Otherwise it
picks the action with the highest Q-value (**exploit**), breaking ties at
random. ε starts at `0.3` and decays every episode down to `0.01`, so the agent
explores a lot at first and relies on what it has learned later on.

### Learning

After every move, the agent nudges its estimate toward what it just observed:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]
$$

- **α (alpha)** is the learning rate: how far each update moves the estimate.
- **γ (gamma)** is the discount factor: how much future reward is worth now.
- When `s'` is the goal there is no future, so the target is just `r`.

Over many episodes, the +1 at the goal spreads backward square by square until
every square on the route "knows" which way leads home.

## Configuration

All settings are constants at the top of [`q_learning.py`](q_learning.py):

| Constant       | Default | Description                                          |
| -------------- | ------- | ---------------------------------------------------- |
| `DEFAULT_MAZE` | 10×10   | Layout used when no other maze is given              |
| `ALPHA`        | `0.5`   | Learning rate                                        |
| `GAMMA`        | `0.95`  | Discount factor                                      |
| `MAX_STEPS`    | `500`   | Step limit before an episode is abandoned            |
| `EPISODES`     | `200`   | Number of training episodes                          |
| `EPS_START`    | `0.3`   | Initial exploration rate                             |
| `EPS_MIN`      | `0.01`  | Lowest exploration rate                              |
| `EPS_DECAY`    | `0.97`  | Exploration rate is multiplied by this every episode |

## Custom mazes

A maze is plain text, one row per line:

| Character | Meaning      |
| --------- | ------------ |
| `.`       | Open floor   |
| `#`       | Wall         |
| `S`       | Start        |
| `G`       | Goal         |

For example, [`mazes/winding.txt`](mazes/winding.txt):

```text
S.....#........
.####.#.######.
.#....#......#.
.#.#######.#.#.
.#.........#.#.
.#########.#.#.
...........#..G
```

A maze can be any size and doesn't have to be square, but every row must be
the same width. It needs exactly one `S`, exactly one `G` and an open path
between them. Blank lines and spaces around rows are ignored. Anything else is
rejected with a message saying what's wrong:

```text
$ python q_learning.py my_maze.txt
q_learning.py: error: can't use maze 'my_maze.txt': there's no open path from 'S' to 'G'
```

There are three ways to use a maze:

```sh
python q_learning.py my_maze.txt           # from a file
cat my_maze.txt | python q_learning.py -   # from standard input
```

```python
ql.load_maze(["S.#", "..G"])         # from code (or one multi-line string)
```

The start, goal and list of states are worked out from the maze you give.
Larger mazes may need a higher `MAX_STEPS` or `EPISODES` to train fully.

## Using it as a module

Every building block can be imported and used on its own:

```python
import random
from pathlib import Path

import q_learning as ql

random.seed(42)
ql.load_maze(Path("mazes/winding.txt").read_text())  # optional: the default maze otherwise
Q, history = ql.train()  # history = steps taken in each episode
route = ql.best_route(Q)

print(f"Learned a {len(route) - 1}-step route")
ql.show(Q, route)  # print the maze with the route drawn on it
ql.show()          # print just the empty maze

picture = ql.render_maze(Q, route)  # same drawing, returned as a string
```

## Project structure

```
.
├── q_learning.py     # environment, agent, training loop and the 8-step walkthrough
├── mazes/            # example maze files to train on
├── pyproject.toml    # project metadata (no dependencies)
└── README.md
```
