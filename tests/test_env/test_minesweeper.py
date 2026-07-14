import pytest
from diffregllm.rl.minesweeper import MinesweeperEnv


def test_reset_returns_valid_grid():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    obs = env.reset()
    assert "mine" in obs.lower() or "Minesweeper" in obs


def test_reveal_safe_cell_returns_number():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    safe_row, safe_col = None, None
    for r in range(5):
        for c in range(5):
            if not env._mine_positions[r][c]:
                safe_row, safe_col = r, c
                break
        if safe_row is not None:
            break
    obs, reward, done = env.step(f"reveal {safe_row} {safe_col}")
    assert "Cell" in obs
    assert not done
    assert env.queries_used == 1


def test_reveal_mine_ends_episode():
    env = MinesweeperEnv(grid_size=5, num_mines=1, seed=42)
    env.reset()
    for r in range(5):
        for c in range(5):
            if env._mine_positions[r][c]:
                obs, _, done = env.step(f"reveal {r} {c}")
                assert "BOOM" in obs or "mine" in obs.lower()
                break


def test_flag_tracks_position():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    env.step("flag 2 3")
    assert (2, 3) in env._flags


def test_verify_correct_flags():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    mine_coords = []
    for r in range(5):
        for c in range(5):
            if env._mine_positions[r][c]:
                mine_coords.append(f"{r} {c}")
    answer = ", ".join(mine_coords)
    assert env.verify(answer) is True


def test_verify_wrong_flags_fails():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    assert env.verify("0 0, 1 1") is False


def test_render_shows_unrevealed_revealed_flagged():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    rendered = env.render()
    assert "?" in rendered
    safe_row, safe_col = None, None
    for r in range(5):
        for c in range(5):
            if not env._mine_positions[r][c]:
                safe_row, safe_col = r, c
                break
        if safe_row is not None:
            break
    env.step(f"reveal {safe_row} {safe_col}")
    env.step("flag 1 1")
    rendered2 = env.render()
    assert "F" in rendered2
