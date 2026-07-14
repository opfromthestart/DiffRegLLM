import random
from .base_env import GridEnv


class NonogramEnv(GridEnv):
    def __init__(self, grid_size=10, seed=None, density=0.5, **kwargs):
        super().__init__(grid_size=grid_size, **kwargs)
        self._seed_val = seed
        self.density = density
        self._solution = None
        self._row_clues = None
        self._col_clues = None
        self._player_grid = None
        self._game_over = False

    def _compute_clues(self, grid):
        row_clues = []
        for r in range(self.grid_size):
            clues = []
            count = 0
            for c in range(self.grid_size):
                if grid[r][c] == 1:
                    count += 1
                elif count > 0:
                    clues.append(count)
                    count = 0
            if count > 0:
                clues.append(count)
            if not clues:
                clues = [0]
            row_clues.append(clues)

        col_clues = []
        for c in range(self.grid_size):
            clues = []
            count = 0
            for r in range(self.grid_size):
                if grid[r][c] == 1:
                    count += 1
                elif count > 0:
                    clues.append(count)
                    count = 0
            if count > 0:
                clues.append(count)
            if not clues:
                clues = [0]
            col_clues.append(clues)

        return row_clues, col_clues

    def reset(self) -> str:
        rng = random.Random(self._seed_val)
        grid_size = self.grid_size
        self._solution = [
            [1 if rng.random() < self.density else 0 for _ in range(grid_size)]
            for _ in range(grid_size)
        ]
        self._row_clues, self._col_clues = self._compute_clues(self._solution)
        self._player_grid = [[-1] * grid_size for _ in range(grid_size)]
        self._game_over = False
        self.queries_used = 0
        self.final_answer = None

        clue_text = "Row clues:\n"
        for i, clue in enumerate(self._row_clues):
            clue_text += f"  Row {i}: {clue}\n"
        clue_text += "Column clues:\n"
        for i, clue in enumerate(self._col_clues):
            clue_text += f"  Col {i}: {clue}\n"

        return (
            f"Nonogram {grid_size}x{grid_size}. Fill cells to match clues.\n"
            f"Query cost: {self.query_cost} per reveal.\n"
            f"Actions: 'reveal R C', 'fill R C', 'mark_empty R C', 'submit <grid>'\n\n"
            f"{clue_text}"
        )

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
            val = self._solution[r][c]
            self._player_grid[r][c] = val
            return f"Cell ({r},{c}) = {val} ({'filled' if val else 'empty'}).", 0.0, False

        if action.startswith("fill"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: fill R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            if self._player_grid[r][c] == -1:
                self._player_grid[r][c] = 1
            return f"Filled cell ({r},{c}).", 0.0, False

        if action.startswith("mark_empty"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: mark_empty R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            self._player_grid[r][c] = 0
            return f"Marked cell ({r},{c}) as empty.", 0.0, False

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
            for r in range(self.grid_size):
                vals = [int(x) for x in lines[r].split()]
                if len(vals) != self.grid_size:
                    return False
                for c in range(self.grid_size):
                    if vals[c] != self._solution[r][c]:
                        return False
            return True
        except Exception:
            return False

    def render(self) -> str:
        symbol = {1: "#", 0: ".", -1: "?"}
        rows = []
        for r in range(self.grid_size):
            row = [symbol.get(self._player_grid[r][c], "?") for c in range(self.grid_size)]
            rows.append(" ".join(row))
        return "\n".join(rows)
