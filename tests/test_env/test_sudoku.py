import pytest
from diffregllm.rl.sudoku import SudokuEnv


def test_reset_shows_partial_grid():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    obs = env.reset()
    assert "Sudoku" in obs or "grid" in obs.lower()
    visible = sum(1 for r in range(9) for c in range(9) if env._revealed[r][c])
    assert visible < 81


def test_reveal_cell_returns_given_value():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    env.reset()
    for r in range(9):
        for c in range(9):
            if not env._revealed[r][c]:
                obs, _, _ = env.step(f"reveal {r} {c}")
                expected_val = env._grid[r][c] if env._grid[r][c] != 0 else "empty"
                assert str(expected_val) in obs or "empty" in obs
                assert env.queries_used == 1
                return
    pytest.skip("All cells already revealed")


def test_set_empty_cell():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    env.reset()
    obs, _, _ = env.step("set 0 0 5")
    assert "set" in obs.lower() or "Set" in obs


def test_set_non_empty_cell_fails():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    env.reset()
    for r in range(9):
        for c in range(9):
            if (r, c) in env._given_cells:
                obs, _, _ = env.step(f"set {r} {c} 5")
                assert "cannot" in obs.lower() or "fail" in obs.lower()
                return


def test_verify_correct_grid():
    env = SudokuEnv(grid_size=9, given_fraction=0.9, seed=42)
    env.reset()
    rows = []
    for r in range(9):
        row = [str(env._grid[r][c]) for c in range(9)]
        rows.append(" ".join(row))
    answer = "\n".join(rows)
    assert env.verify(answer) is True


def test_verify_incorrect_grid_fails():
    env = SudokuEnv(grid_size=9, given_fraction=0.9, seed=42)
    env.reset()
    assert env.verify("1 " * 81) is False


def test_render_shows_revealed_and_question_marks():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    env.reset()
    rendered = env.render()
    assert "?" in rendered or "." in rendered
    for r in range(9):
        for c in range(9):
            if env._revealed[r][c]:
                env.step(f"reveal {r} {c}")
                break
        break
    rendered2 = env.render()
    digit_count = sum(1 for ch in rendered2 if ch.isdigit())
    assert digit_count > 0
