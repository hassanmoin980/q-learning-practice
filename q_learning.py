"""
    Created by: Hassan Moin
--------------------------------
This python file teaches you Q-learning in 8 steps (plus an optional 9th step).
"""

import random


def find(ch: str) -> tuple[int, int] | None:
    """returns the location of a square

    Args:
        ch (str): character that needs to be searched in the maze

    Returns:
        tuple[int, int] | None: coordinates of the square
    """
    for y, row in enumerate(MAZE):
        for x, col in enumerate(row):
            if col == ch:
                # print(f"{x}", f"{y}")  # prints out square locations
                return (x, y)


def step(s, a):
    dx, dy = ACTIONS[a]
    if s is not None:
        x, y = s[0] + dx, s[1] + dy

    # check if state is inside the maze and not on a block
    inside = 0 <= y < len(MAZE[1]) and 0 <= x < len(MAZE[0])
    if not inside or MAZE[y][x] == "#":
        # blocked. stay where you are
        x, y = s  # type:ignore

    s2 = (x, y)
    if s2 == GOAL:
        # reached the goal, +1, episode over
        return s2, 1.0, True
    # any other step costs a little
    return s2, -0.01, False


def initialize_q_table() -> dict:
    return {s: [0.0, 0.0, 0.0, 0.0] for s in STATES}


def choose(Q, s, eps):
    if random.random() < eps:
        # explore
        return random.randrange(4)
    best = max(Q[s])
    ties = [a for a in range(4) if Q[s][a] == best]

    # exploit
    return random.choices(ties)[0]


def learn(Q, s, a, r, s2, done):
    if done:
        target = r
    else:
        target = r + GAMMA * max(Q[s2])
    Q[s][a] = Q[s][a] + ALPHA * (target - Q[s][a])


def run_episode(Q, eps):
    s = START
    for n in range(1, MAX_STEPS + 1):
        a = choose(Q, s, eps)
        s2, r, done = step(s, a)
        learn(Q, s, a, r, s2, done)
        if done:
            return n
        s = s2
    return MAX_STEPS


def train():
    Q = initialize_q_table()
    history = []
    for k in range(EPISODES):
        eps = max(EPS_MIN, EPS_START * EPS_DECAY**k)
        n = run_episode(Q, eps)
        history.append(n)
        if k % 20 == 0:
            print(f"episode {k:3d}  eps = {eps:.3f} steps = {n}")
    return Q, history


def best_route(Q):
    s = START
    route = [s]
    while s != GOAL and len(route) <= len(STATES):
        a = Q[s].index(max(Q[s]))
        s, _, _ = step(s, a)
        route.append(s)
    return route


def show(Q, route):
    for y, row in enumerate(MAZE):
        line = ""
        for x, col in enumerate(row):
            if col in "#SG":
                line += col
            elif (x, y) in route:
                line += ARROWS[Q[(x, y)].index(max(Q[(x, y)]))]
            else:
                line += "."
        print(line)


if __name__ == "__main__":
    # region STEP 0: initialize MAZE[y][x]
    MAZE: list = [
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
    # endregion

    # region STEP 1: model states 's'
    START: tuple[int, int] | None = find("S")
    GOAL: tuple[int, int] | None = find("G")
    STATES: list[tuple[int, int]] = [
        (x, y) for y, row in enumerate(MAZE) for x, col in enumerate(row) if col != "#"
    ]
    print(f"START: {START}, GOAL: {GOAL}, # of STATES: {len(STATES)}")

    # endregion

    # region STEP 2: model actions 'a' and step function
    ACTIONS: list = [
        (0, -1),  # up ---> 0
        (1, 0),  # right ---> 1
        (0, 1),  # down ---> 2
        (-1, 0),  # left ---> 3
    ]

    ARROWS = "^>V<"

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
    ALPHA = 0.5  # learning rate
    GAMMA = 0.95  # discount factor

    Q = initialize_q_table()

    learn(Q, (8, 0), 1, 1.0, (9, 0), True)
    print(Q[(8, 0)][1])

    learn(Q, (8, 0), 1, 1.0, (9, 0), True)
    print(Q[(8, 0)][1])

    learn(Q, (7, 0), 1, -0.01, (8, 0), False)
    print(Q[(7, 0)][1])

    # endregion

    # region STEP 6: One episode: choose --> step --> learn
    MAX_STEPS = 500
    Q = initialize_q_table()
    print([run_episode(Q, 0.3) for _ in range(8)])
    # endregion

    # region STEP 7: Training
    EPISODES = 200
    EPS_START = 0.3
    EPS_MIN = 0.01
    EPS_DECAY = 0.97
    random.seed(0)
    Q, history = train()
    # endregion

    # region STEP 8: Print maze
    route = best_route(Q)
    print("learned route:", len(route) - 1, "steps")
    show(Q, route)
    # endregion
