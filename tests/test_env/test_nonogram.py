import pytest
from diffregllm.rl.nonogram import NonogramEnv


def test_reset_shows_clues():
    env = NonogramEnv(grid_size=5, seed=42)
    obs = env.reset()
    assert "clue" in obs.lower() or "row" in obs.lower()


def test_reveal_cell_returns_value():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    obs, _, done = env.step("reveal 2 2")
    assert not done
    assert env.queries_used == 1


def test_fill_and_mark_empty():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    env.step("fill 1 1")
    env.step("mark_empty 3 3")
    rendered = env.render()
    assert "#" in rendered or "X" in rendered


def test_verify_correct_solution():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    rows = []
    for r in range(5):
        row = [str(env._solution[r][c]) for c in range(5)]
        rows.append(" ".join(row))
    answer = "\n".join(rows)
    assert env.verify(answer) is True


def test_verify_wrong_solution_fails():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    assert env.verify("0 " * 25) is False


def test_render_shows_filled_empty_unknown():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    rendered = env.render()
    assert "?" in rendered
