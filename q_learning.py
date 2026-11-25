"""
    Created by: Hassan Moin
--------------------------------
This python file teaches you Q-learning in 8 steps (plus an optional 9th step).
"""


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


if __name__ == "__main__":
    # STEP 0: initialize MAZE[y][x]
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

    # STEP 1: model states 's'
    START: tuple[int, int] | None = find("S")
    GOAL: tuple[int, int] | None = find("G")
    STATES: list[tuple[int, int]] = [
        (x, y) for y, row in enumerate(MAZE) for x, col in enumerate(row) if col != "#"
    ]
    print(f"START: {START}, GOAL: {GOAL}, # of STATES: {len(STATES)}")

    # STEP 2: model actions 'a' and step function
    ACTIONS: list = [
        (0, -1),  # up ---> 0
        (1, 0),  # right ---> 1
        (0, 1),  # down ---> 2
        (-1, 0),  # left ---> 3
    ]

    dx, dy = ACTIONS[0]

    if START is not None:
        x, y = START[0] + dx, START[1] + dy

    inside = 0 <= y < len(MAZE[1]) and 0 <= x < len(MAZE[0])
    if not inside or MAZE[y][x] == "#":
        pass
