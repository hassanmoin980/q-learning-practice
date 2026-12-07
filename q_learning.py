"""
Q-learning tutorial: teaching an agent to find its way through a maze.

Created by: Hassan Moin

The functions below are the building blocks of Q-learning. Run this file to
walk through them one step at a time:

    1. model the states        5. learn from a single step
    2. model the actions       6. run one full episode
    3. build the Q-table       7. train over many episodes
    4. choose actions          8. print the learned route
"""

import argparse
import io
import random
import sys
from pathlib import Path

# Maps each state (x, y) to the estimated value of each action from there.
QTable = dict[tuple[int, int], list[float]]

# --- Environment -------------------------------------------------------------
# A maze is a list of equal-length rows, indexed as maze[y][x]. 'S' is the
# start, 'G' is the goal, '#' is a wall and '.' is open floor the agent can
# walk on. This is the maze used unless you load another with `load_maze()`
# or pass a maze file on the command line.
DEFAULT_MAZE: list[str] = [
    "......#..G",
    ".####.#.##",
    ".#....#...",
    ".#.####.#.",
    ".#......#.",
    ".######.#.",
    "......#.#.",
    "####..#.#.",
    "...#......",
    "S.....###.",
]

# The order matters: an action is just an index into this list.
ACTIONS: list[tuple[int, int]] = [
    (0, -1),  # 0: up
    (1, 0),  # 1: right
    (0, 1),  # 2: down
    (-1, 0),  # 3: left
]
ARROWS = "↑→↓←"  # same order as ACTIONS, used when drawing the route
ACTION_NAMES = ["up", "right", "down", "left"]  # same order again, for printing

# --- Hyperparameters ---------------------------------------------------------
ALPHA = 0.5  # learning rate: how far each update moves the old estimate
GAMMA = 0.95  # discount factor: how much future rewards are worth today
MAX_STEPS = 500  # give up on an episode if the goal isn't reached by then

EPISODES = 200
EPS_START = 0.3  # start out exploring 30% of the time...
EPS_MIN = 0.01  # ...and never drop below 1%
EPS_DECAY = 0.97  # multiply epsilon by this after every episode


# The maze currently in use, and the things worked out from it. They're set by
# `load_maze()`, which is called with DEFAULT_MAZE further down.
MAZE: list[str]
START: tuple[int, int]
GOAL: tuple[int, int]
STATES: list[tuple[int, int]]


def find(ch: str, maze: list[str] | None = None) -> tuple[int, int]:
    """Return the (x, y) position of the first square marked `ch`.

    Searches `maze`, or the current MAZE if no maze is given.

    Raises:
        ValueError: if the maze doesn't contain `ch` at all.
    """
    for y, row in enumerate(MAZE if maze is None else maze):
        for x, col in enumerate(row):
            if col == ch:
                return (x, y)
    # Better to fail loudly here than pass None around and crash later.
    raise ValueError(f"no {ch!r} square in the maze")


def is_open(maze: list[str], x: int, y: int) -> bool:
    """Return True if (x, y) is inside `maze` and isn't a wall."""
    return 0 <= y < len(maze) and 0 <= x < len(maze[0]) and maze[y][x] != "#"


def check_maze(maze: list[str]) -> None:
    """Make sure `maze` is something the agent can actually solve.

    Raises:
        ValueError: explaining what's wrong, if anything is.
    """
    if not maze:
        raise ValueError("the maze is empty")

    width = len(maze[0])
    for y, row in enumerate(maze):
        if len(row) != width:
            raise ValueError(
                f"row {y} is {len(row)} squares wide but row 0 is {width}; "
                "every row must be the same width"
            )
        bad = set(row) - set(".#SG")
        if bad:
            raise ValueError(
                f"row {y} contains {''.join(sorted(bad))!r}; "
                "use only '.' (floor), '#' (wall), 'S' (start) and 'G' (goal)"
            )

    for ch in "SG":
        count = sum(row.count(ch) for row in maze)
        if count != 1:
            raise ValueError(f"the maze needs exactly one {ch!r}, but has {count}")

    # Flood-fill outward from the start. If that never reaches the goal, no
    # amount of training will either.
    start = find("S", maze)
    seen = {start}
    todo = [start]
    while todo:
        x, y = todo.pop()
        for dx, dy in ACTIONS:
            nxt = (x + dx, y + dy)
            if nxt not in seen and is_open(maze, *nxt):
                seen.add(nxt)
                todo.append(nxt)
    if find("G", maze) not in seen:
        raise ValueError("there's no open path from 'S' to 'G'")


def load_maze(maze: list[str] | str) -> None:
    """Switch to a new maze. Every function in this file then uses it.

    `maze` is either a list of rows or a single string with one row per line
    (for example the contents of a maze file). Blank lines and whitespace
    around each row are ignored.

    Raises:
        ValueError: if the maze is malformed or the goal can't be reached.
            The current maze is left unchanged.
    """
    global MAZE, START, GOAL, STATES

    lines = maze.splitlines() if isinstance(maze, str) else maze
    rows = [line.strip() for line in lines if line.strip()]
    check_maze(rows)

    MAZE = rows
    # Derived from the maze, so they're always in step with the layout.
    START = find("S")
    GOAL = find("G")
    STATES = [
        (x, y) for y, row in enumerate(MAZE) for x, col in enumerate(row) if col != "#"
    ]


load_maze(DEFAULT_MAZE)


def step(s: tuple[int, int], a: int) -> tuple[tuple[int, int], float, bool]:
    """Take action `a` from state `s`.

    Returns:
        (next_state, reward, done)
    """
    dx, dy = ACTIONS[a]
    x, y = s[0] + dx, s[1] + dy

    # Walking off the edge or into a wall just leaves you where you were.
    if not is_open(MAZE, x, y):
        x, y = s

    s2 = (x, y)
    if s2 == GOAL:
        # reached the goal, +1, episode over
        return s2, 1.0, True
    # Any other step costs a little, which pushes the agent toward short routes.
    return s2, -0.01, False


def initialize_q_table() -> QTable:
    """Start with no knowledge: every action in every state is worth 0."""
    return {s: [0.0] * len(ACTIONS) for s in STATES}


def choose(Q: QTable, s: tuple[int, int], eps: float) -> int:
    """Pick an action using epsilon-greedy.

    With probability `eps` we explore (random action), otherwise we exploit
    the best known action. Ties are broken randomly so the agent doesn't get
    stuck always preferring 'up' while the table is still all zeros.
    """
    if random.random() < eps:
        return random.randrange(len(ACTIONS))

    best = max(Q[s])
    ties = [a for a, value in enumerate(Q[s]) if value == best]
    return random.choice(ties)


def learn(
    Q: QTable,
    s: tuple[int, int],
    a: int,
    r: float,
    s2: tuple[int, int],
    done: bool,
) -> None:
    """Apply the Q-learning update for a single (s, a, r, s2) transition.

    Q(s, a) <- Q(s, a) + ALPHA * (target - Q(s, a))
    """
    # Nothing comes after the goal, so its target is just the reward.
    # Otherwise, add the discounted value of the best move from s2.
    target = r if done else r + GAMMA * max(Q[s2])
    Q[s][a] += ALPHA * (target - Q[s][a])


def run_episode(Q: QTable, eps: float) -> int:
    """Run one episode from START, learning as we go.

    Returns the number of steps taken (MAX_STEPS if the goal wasn't reached).
    """
    s = START
    for n in range(1, MAX_STEPS + 1):
        a = choose(Q, s, eps)
        s2, r, done = step(s, a)
        learn(Q, s, a, r, s2, done)
        if done:
            return n
        s = s2
    return MAX_STEPS


def train() -> tuple[QTable, list[int]]:
    """Train a fresh Q-table over EPISODES episodes.

    Returns the trained table and the number of steps each episode took.
    """
    Q = initialize_q_table()
    history = []
    for k in range(EPISODES):
        # Explore a lot early on, then lean more and more on what we've learned.
        eps = max(EPS_MIN, EPS_START * EPS_DECAY**k)
        n = run_episode(Q, eps)
        history.append(n)
        if k % 20 == 0:
            print(f"  episode {k:3d}  eps = {eps:.3f}  steps = {n}")
    return Q, history


def next_to(
    target: tuple[int, int], avoid: tuple[int, int] | None = None
) -> tuple[tuple[int, int], int] | None:
    """Find a square one move away from `target`, and the move that gets there.

    Returns (square, action), or None if no open square leads to `target`.
    `avoid` is a square that mustn't be picked. The tutorial uses this to find
    squares to demonstrate on, whatever the maze looks like.
    """
    for s in STATES:
        if s in (target, avoid):
            continue
        for a in range(len(ACTIONS)):
            if step(s, a)[0] == target:
                return s, a
    return None


def greedy_action(Q: QTable, s: tuple[int, int]) -> int:
    """Return the action with the highest Q-value in state `s`."""
    return Q[s].index(max(Q[s]))


def best_route(Q: QTable) -> list[tuple[int, int]]:
    """Follow the greedy policy from START and return every square visited."""
    s = START
    route = [s]
    # A route can't be longer than the number of open squares, so if we hit
    # that limit the policy is going in circles and we stop.
    while s != GOAL and len(route) <= len(STATES):
        s, _, _ = step(s, greedy_action(Q, s))
        route.append(s)
    return route


def render_maze(
    Q: QTable | None = None, route: list[tuple[int, int]] | None = None
) -> str:
    """Draw the maze as a box, with an arrow on each square of `route`.

    Call it with no arguments to draw just the empty maze. Each square is
    three characters wide, which makes it look roughly square in a terminal.
    """
    on_route = set(route or [])
    width = len(MAZE[0])

    lines = ["┌" + "───" * width + "┐"]
    for y, row in enumerate(MAZE):
        cells = []
        for x, col in enumerate(row):
            if col == "#":
                cells.append("███")
            elif col in "SG":
                cells.append(f" {col} ")
            elif Q is not None and (x, y) in on_route:
                cells.append(f" {ARROWS[greedy_action(Q, (x, y))]} ")
            else:
                cells.append(" · ")
        lines.append("│" + "".join(cells) + "│")
    lines.append("└" + "───" * width + "┘")

    legend = " S start   G goal   ███ wall"
    if on_route:
        legend += "   ↑→↓← learned route"
    lines.append(legend)
    return "\n".join(lines)


def show(Q: QTable | None = None, route: list[tuple[int, int]] | None = None) -> None:
    """Print the maze. See `render_maze` for the arguments."""
    print(render_maze(Q, route))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Walk through Q-learning step by step on a maze.",
        epilog="A maze file has one row per line, all the same width: "
        "'.' is floor, '#' is a wall, 'S' is the start and 'G' is the goal.",
    )
    parser.add_argument(
        "maze",
        nargs="?",
        help="text file with a maze to use instead of the built-in one "
        "('-' reads it from standard input)",
    )
    args = parser.parse_args(argv)

    # The maze is drawn with box-drawing characters. On Windows, output that's
    # piped or redirected to a file defaults to a legacy code page that can't
    # encode them, so switch to UTF-8 instead of crashing.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.maze:
        try:
            if args.maze == "-":
                text = sys.stdin.read()
            else:
                text = Path(args.maze).read_text(encoding="utf-8")
            load_maze(text)
        except (OSError, ValueError) as e:
            parser.error(f"can't use maze {args.maze!r}: {e}")

    # Seed once up front so every run of the tutorial prints the same numbers.
    random.seed(0)

    # region STEP 1: model states 's'
    print("STEP 1: states")
    print(f"  start = {START}, goal = {GOAL}, open squares = {len(STATES)}")
    show()
    # endregion

    # region STEP 2: model actions 'a' and the step function
    print("STEP 2: actions")
    for a, name in enumerate(ACTION_NAMES):
        result = step(START, a)
        blocked = "  (blocked, so it stays put)" if result[0] == START else ""
        print(f"  {name} from start: {result}{blocked}")
    # The maze is checked to be solvable, so something always leads to the goal.
    near_goal, into_goal = next_to(GOAL)  # type: ignore[misc]
    print(
        f"  {ACTION_NAMES[into_goal]} from {near_goal} into the goal:",
        step(near_goal, into_goal),
    )
    # endregion

    # region STEP 3: initialize the Q-table (the agent's brain)
    print("STEP 3: Q-table")
    Q = initialize_q_table()
    print(f"  {len(Q)} states, start square looks like {Q[START]}")
    # endregion

    # region STEP 4: choose an epsilon-greedy action (exploration + exploitation)
    print("STEP 4: epsilon-greedy")
    Q[START][1] = 0.5  # pretend 'right' is a good move from the start
    print("  eps = 0.0 (always exploit):", [choose(Q, START, 0.0) for _ in range(10)])
    print("  eps = 1.0 (always explore):", [choose(Q, START, 1.0) for _ in range(10)])
    # endregion

    # region STEP 5: learn from one step
    # Each update moves Q halfway (ALPHA = 0.5) toward the target, and the
    # value of reaching the goal leaks back to the square before it.
    print("STEP 5: learning")
    Q = initialize_q_table()
    s, a = near_goal, into_goal
    s2, r, done = step(s, a)
    learn(Q, s, a, r, s2, done)
    print("  next to goal, 1st update:", Q[s][a])
    learn(Q, s, a, r, s2, done)
    print("  next to goal, 2nd update:", Q[s][a])
    # In a tiny maze there may be no square further back to show.
    further = next_to(near_goal, avoid=GOAL)
    if further is not None:
        s, a = further
        s2, r, done = step(s, a)
        learn(Q, s, a, r, s2, done)
        print(f"  one square further back: {Q[s][a]:.4f}")
    # endregion

    # region STEP 6: one episode: choose -> step -> learn
    print("STEP 6: episodes (steps taken in each)")
    Q = initialize_q_table()
    print(" ", [run_episode(Q, 0.3) for _ in range(8)])
    # endregion

    # region STEP 7: training
    print("STEP 7: training")
    Q, _ = train()
    # endregion

    # region STEP 8: print the learned route
    print("STEP 8: learned route")
    route = best_route(Q)
    if route[-1] == GOAL:
        print(f"  {len(route) - 1} steps")
    else:
        print("  the agent hasn't learned a way to the goal yet; try more EPISODES")
    show(Q, route)
    # endregion


if __name__ == "__main__":
    main()
