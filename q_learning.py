"""
    Created by: Hassan Moin
--------------------------------
This python file teaches you Q-learning in 8 steps (plus an optional 9th step).
"""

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


for y, row in enumerate(MAZE):
    for x, col in enumerate(row):
        print(f"{x}", f"{y}")  # prints out square locations
