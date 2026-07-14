import random
from .base_env import GridEnv


class SudokuEnv(GridEnv):
    def __init__(self, grid_size=9, given_fraction=0.3, seed=None, **kwargs):
        super().__init__(grid_size=grid_size, **kwargs)
        self.given_fraction = given_fraction
        self._seed_val = seed
        self._grid = None
        self._revealed = None
        self._given_cells = None
        self._player_values = None
        self._blanked_cells = None
        self._game_over = False

    def reset(self) -> str:
        rng = random.Random(self._seed_val)
        self._grid = self._generate_sudoku(rng)
        self._revealed = [[False] * self.grid_size for _ in range(self.grid_size)]
        self._player_values = [[0] * self.grid_size for _ in range(self.grid_size)]
        self._given_cells = set()
        self._blanked_cells = set()
        self._game_over = False
        self.queries_used = 0
        self.final_answer = None

        all_cells = [(r, c) for r in range(self.grid_size) for c in range(self.grid_size)]
        num_blank = int(len(all_cells) * (1 - self.given_fraction))
        blanked = set(rng.sample(all_cells, num_blank))
        self._blanked_cells = blanked

        non_blanked = [cell for cell in all_cells if cell not in blanked]
        num_reveal = max(1, int(len(non_blanked) * self.given_fraction))
        to_reveal = rng.sample(non_blanked, min(num_reveal, len(non_blanked)))
        for r, c in to_reveal:
            self._revealed[r][c] = True
            self._given_cells.add((r, c))
            self._player_values[r][c] = self._grid[r][c]

        return (
            f"Sudoku {self.grid_size}x{self.grid_size}. Fill in all empty cells.\n"
            f"Query cost: {self.query_cost} per reveal of a hidden given number.\n"
            f"Actions: 'reveal R C' to see hidden given, 'set R C V' to place value V, "
            f"'submit' followed by the full grid (9 rows, space-separated digits).\n"
            f"Initial grid:\n{self.render()}"
        )

    def _generate_sudoku(self, rng):
        side = self.grid_size
        base = side
        import math
        sub = int(math.sqrt(side))

        def pattern(r, c):
            return (sub * (r % sub) + r // sub + c) % base

        def shuffle(s):
            return rng.sample(s, len(s))

        rows = [g * sub + r for g in shuffle(range(sub)) for r in shuffle(range(sub))]
        cols = [g * sub + c for g in shuffle(range(sub)) for c in shuffle(range(sub))]
        nums = shuffle(range(1, base + 1))

        board = [[nums[pattern(r, c)] for c in cols] for r in rows]

        return board

    def step(self, action: str):
        if self._game_over:
            return "Game over.", 0.0, True

        action = action.strip().lower()

        if action.startswith("reveal"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: reveal R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            self.queries_used += 1
            if (r, c) in self._given_cells and self._revealed[r][c]:
                return f"Cell ({r},{c}) is already revealed: {self._grid[r][c]}", 0.0, False
            self._revealed[r][c] = True
            if (r, c) not in self._blanked_cells:
                self._given_cells.add((r, c))
                self._player_values[r][c] = self._grid[r][c]
                return f"Cell ({r},{c}) revealed: {self._grid[r][c]}", 0.0, False
            else:
                return f"Cell ({r},{c}) is empty (originally blank).", 0.0, False

        if action.startswith("set"):
            parts = action.split()
            if len(parts) != 4:
                return "Invalid. Use: set R C V", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
                v = int(parts[3])
            except ValueError:
                return "Invalid parameters.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            if (r, c) in self._given_cells:
                return f"Cannot overwrite given cell ({r},{c}) which is {self._grid[r][c]}.", 0.0, False
            if not (1 <= v <= self.grid_size):
                return f"Value must be between 1 and {self.grid_size}.", 0.0, False
            self._player_values[r][c] = v
            return f"Set cell ({r},{c}) to {v}.", 0.0, False

        if action.startswith("submit"):
            self.final_answer = action[len("submit "):].strip()
            self._game_over = True
            return f"Submitted.", 0.0, True

        return f"Unknown action: '{action}'", 0.0, False

    def verify(self, answer: str) -> bool:
        try:
            lines = [l.strip() for l in answer.strip().split("\n") if l.strip()]
            if len(lines) != self.grid_size:
                return False
            grid = []
            for line in lines:
                row = [int(x) for x in line.split()]
                if len(row) != self.grid_size:
                    return False
                grid.append(row)

            side = self.grid_size
            import math
            sub = int(math.sqrt(side))
            for r in range(side):
                seen = set()
                for c in range(side):
                    if grid[r][c] < 1 or grid[r][c] > side:
                        return False
                    seen.add(grid[r][c])
                if len(seen) != side:
                    return False
            for c in range(side):
                seen = set()
                for r in range(side):
                    seen.add(grid[r][c])
                if len(seen) != side:
                    return False
            for box_r in range(sub):
                for box_c in range(sub):
                    seen = set()
                    for r in range(box_r * sub, (box_r + 1) * sub):
                        for c in range(box_c * sub, (box_c + 1) * sub):
                            seen.add(grid[r][c])
                    if len(seen) != side:
                        return False
            return True
        except Exception:
            return False

    def render(self) -> str:
        rows = []
        for r in range(self.grid_size):
            row = []
            for c in range(self.grid_size):
                if self._player_values[r][c] != 0:
                    row.append(str(self._player_values[r][c]))
                elif self._revealed[r][c]:
                    row.append(".")
                else:
                    row.append("?")
            rows.append(" ".join(row))
        return "\n".join(rows)
