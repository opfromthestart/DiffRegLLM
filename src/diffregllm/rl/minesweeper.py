import random
from .base_env import GridEnv


class MinesweeperEnv(GridEnv):
    def __init__(self, grid_size=8, num_mines=10, seed=None, **kwargs):
        super().__init__(grid_size=grid_size, **kwargs)
        self.num_mines = num_mines
        self._seed_val = seed
        self._mine_positions = None
        self._revealed = None
        self._flags = None
        self._neighbor_counts = None
        self._game_over = False

    def reset(self) -> str:
        rng = random.Random(self._seed_val)
        self._mine_positions = [[False] * self.grid_size for _ in range(self.grid_size)]
        self._revealed = [[False] * self.grid_size for _ in range(self.grid_size)]
        self._flags = set()
        self._neighbor_counts = [[0] * self.grid_size for _ in range(self.grid_size)]
        self._game_over = False
        self.queries_used = 0
        self.final_answer = None

        placed = 0
        while placed < self.num_mines:
            r, c = rng.randint(0, self.grid_size - 1), rng.randint(0, self.grid_size - 1)
            if not self._mine_positions[r][c]:
                self._mine_positions[r][c] = True
                placed += 1

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                count = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                            if self._mine_positions[nr][nc]:
                                count += 1
                self._neighbor_counts[r][c] = count

        return (
            f"Minesweeper {self.grid_size}x{self.grid_size} with {self.num_mines} mines.\n"
            f"Query cost: {self.query_cost} per reveal.\n"
            f"Actions: 'reveal R C' or 'flag R C' or 'submit R1 C1, R2 C2, ...'\n"
            f"Submit comma-separated coordinates of all mine positions when ready."
        )

    def step(self, action: str):
        if self._game_over:
            return "Game is already over.", 0.0, True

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
            if self._mine_positions[r][c]:
                self._game_over = True
                return f"BOOM! Cell ({r},{c}) was a mine. Episode failed.", -1.0, True
            self._revealed[r][c] = True
            return f"Cell ({r},{c}) = {self._neighbor_counts[r][c]} adjacent mines.", 0.0, False

        if action.startswith("flag"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: flag R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            self._flags.add((r, c))
            return f"Flag placed at ({r},{c}). Total flags: {len(self._flags)}", 0.0, False

        if action.startswith("submit"):
            self.final_answer = action[len("submit "):].strip()
            self._game_over = True
            return f"Submitted answer: {self.final_answer}", 0.0, True

        return f"Unknown action: '{action}'. Use reveal, flag, or submit.", 0.0, False

    def verify(self, answer: str) -> bool:
        try:
            pairs = [p.strip() for p in answer.split(",") if p.strip()]
            submitted = set()
            for pair in pairs:
                parts = pair.split()
                if len(parts) != 2:
                    return False
                r, c = int(parts[0]), int(parts[1])
                submitted.add((r, c))
            expected = set()
            for r in range(self.grid_size):
                for c in range(self.grid_size):
                    if self._mine_positions[r][c]:
                        expected.add((r, c))
            return submitted == expected
        except (ValueError, IndexError):
            return False

    def render(self) -> str:
        rows = []
        for r in range(self.grid_size):
            row = []
            for c in range(self.grid_size):
                if (r, c) in self._flags:
                    row.append("F")
                elif self._revealed[r][c]:
                    if self._mine_positions[r][c]:
                        row.append("*")
                    else:
                        row.append(str(self._neighbor_counts[r][c]))
                else:
                    row.append("?")
            rows.append(" ".join(row))
        return "\n".join(rows)
