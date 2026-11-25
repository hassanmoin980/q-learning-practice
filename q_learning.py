"""
    Created by: Hassan Moin
--------------------------------
This python file teaches you Q-learning in 8 steps (plus an optional 9th step).
"""


def find(ch: str) -> tuple[int, int] | None:
    """returns the location of a square

    Args:
        ch (str): symbol that needs to be searched in the maze

    Returns:
        tuple[int, int] | None: coordinates of the square
    """
    for y, row in enumerate(MAZE):
        for x, col in enumerate(row):
            if col == ch:
                print(f"{x}", f"{y}")  # prints out square locations
                return (x, y)


if __name__ == "__main__":
    # initialize MAZE[y][x]
    MAZE = [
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

START = find("S")
GOAL = find("G")
pass
