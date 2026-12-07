"""
    Created by: Hassan Moin
--------------------------------
This python file teaches you Q-learning in 8 steps (plus an optional 9th step).
"""

import random

# Maps each state (x, y) to the estimated value of each action from there.
QTable = dict[tuple[int, int], list[float]]

# --- Environment -------------------------------------------------------------
# The maze is indexed as MAZE[y][x]. 'S' is the start, 'G' is the goal and
# '#' is a wall. Every other square is open floor the agent can walk on.
MAZE: list[str] = [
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
ARROWS = "^>V<"  # same order as ACTIONS, used when drawing the route

# --- Hyperparameters ---------------------------------------------------------
ALPHA = 0.5  # learning rate: how far each update moves the old estimate
GAMMA = 0.95  # discount factor: how much future rewards are worth today
MAX_STEPS = 500  # give up on an episode if the goal isn't reached by then

EPISODES = 200
EPS_START = 0.3  # start out exploring 30% of the time...
EPS_MIN = 0.01  # ...and never drop below 1%
EPS_DECAY = 0.97  # multiply epsilon by this after every episode


def find(ch: str) -> tuple[int, int]:
    """Return the (x, y) position of the first square marked `ch` in the maze.

    Raises:
        ValueError: if the maze doesn't contain `ch` at all.
    """
    for y, row in enumerate(MAZE):
        for x, col in enumerate(row):
            if col == ch:
                return (x, y)
    # Better to fail loudly here than pass None around and crash later.
    raise ValueError(f"no {ch!r} square in the maze")


# Derived from the maze, so they stay correct if the layout changes.
START: tuple[int, int] = find("S")
GOAL: tuple[int, int] = find("G")
STATES: list[tuple[int, int]] = [
    (x, y) for y, row in enumerate(MAZE) for x, col in enumerate(row) if col != "#"
]


def step(s: tuple[int, int], a: int) -> tuple[tuple[int, int], float, bool]:
    """Take action `a` from state `s`.

    Returns:
        (next_state, reward, done)
    """
    dx, dy = ACTIONS[a]
    x, y = s[0] + dx, s[1] + dy

    # Walking off the edge or into a wall just leaves you where you were.
    inside = 0 <= y < len(MAZE) and 0 <= x < len(MAZE[0])
    if not inside or MAZE[y][x] == "#":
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
            print(f"episode {k:3d}  eps = {eps:.3f} steps = {n}")
    return Q, history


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


def show(Q: QTable, route: list[tuple[int, int]]) -> None:
    """Print the maze with an arrow on each square of the route."""
    on_route = set(route)
    for y, row in enumerate(MAZE):
        line = ""
        for x, col in enumerate(row):
            if col in "#SG":
                line += col
            elif (x, y) in on_route:
                line += ARROWS[greedy_action(Q, (x, y))]
            else:
                line += "."
        print(line)


if __name__ == "__main__":
    # region STEP 1: model states 's'
    print(f"START: {START}, GOAL: {GOAL}, # of STATES: {len(STATES)}")
    # endregion

    # region STEP 2: model actions 'a' and step function
    print(step(START, 1))
    print(step(START, 3))
    print(step((8, 0), 1))

    # endregion

    # region STEP 3: initialize the Q table (agent's brain)
    Q = initialize_q_table()
    print(Q[START])
    print(len(Q))
    # endregion

    # region STEP 4: choosing an eta-greedy action (exploration + exploitation)
    Q = initialize_q_table()
    Q[START][1] = 0.5  # pretend right is good

    # print([choose(Q, START, 0.0) for _ in range(10)])  # never random
    print([choose(Q, START, 1.0) for _ in range(10)])  # always random

    # endregion

    # region STEP 5: learning from one step
    Q = initialize_q_table()

    learn(Q, (8, 0), 1, 1.0, (9, 0), True)
    print(Q[(8, 0)][1])

    learn(Q, (8, 0), 1, 1.0, (9, 0), True)
    print(Q[(8, 0)][1])

    learn(Q, (7, 0), 1, -0.01, (8, 0), False)
    print(Q[(7, 0)][1])

    # endregion

    # region STEP 6: One episode: choose --> step --> learn
    Q = initialize_q_table()
    print([run_episode(Q, 0.3) for _ in range(8)])
    # endregion

    # region STEP 7: Training
    random.seed(0)
    Q, history = train()
    # endregion

    # region STEP 8: Print maze
    route = best_route(Q)
    print("learned route:", len(route) - 1, "steps")
    show(Q, route)
    # endregion
