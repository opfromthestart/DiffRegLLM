import pytest
from diffregllm.rl.base_env import GridEnv


class _TestEnv(GridEnv):
    def __init__(self, grid_size=5):
        super().__init__(grid_size=grid_size)
        self._state = {}

    def reset(self):
        self._state = {
            "revealed": set(),
            "grid": [[0] * self.grid_size for _ in range(self.grid_size)],
        }
        return f"Test grid {self.grid_size}x{self.grid_size}. Submit your answer."

    def step(self, action: str):
        if action.startswith("reveal"):
            parts = action.split()
            if len(parts) == 3:
                r, c = int(parts[1]), int(parts[2])
                self._state["revealed"].add((r, c))
                self.queries_used += 1
                return f"Cell ({r},{c}) = {self._state['grid'][r][c]}", 0.0, False
            return "Invalid reveal format", 0.0, False

        if action.startswith("submit"):
            self.final_answer = action[len("submit "):]
            return f"Submitted: {self.final_answer}", 0.0, True

        return "Unknown action", 0.0, False

    def verify(self, answer: str) -> bool:
        return answer == "correct"

    def render(self) -> str:
        rows = []
        for r in range(self.grid_size):
            row = []
            for c in range(self.grid_size):
                if (r, c) in self._state["revealed"]:
                    row.append(str(self._state["grid"][r][c]))
                else:
                    row.append("?")
            rows.append(" ".join(row))
        return "\n".join(rows)


def test_env_reset_returns_observation():
    env = _TestEnv()
    obs = env.reset()
    assert isinstance(obs, str)
    assert len(obs) > 0


def test_env_step_returns_tuple():
    env = _TestEnv()
    env.reset()
    obs, reward, done = env.step("reveal 0 2")
    assert isinstance(obs, str)
    assert reward == 0.0
    assert done is False


def test_env_tracks_queries():
    env = _TestEnv()
    env.reset()
    for _ in range(5):
        env.step("reveal 0 0")
    assert env.queries_used == 5


def test_env_submit_ends_episode():
    env = _TestEnv()
    env.reset()
    _, _, done = env.step("submit my answer")
    assert done is True
    assert env.final_answer == "my answer"


def test_env_verify():
    env = _TestEnv()
    assert env.verify("correct") is True
    assert env.verify("wrong") is False


def test_env_query_cost_default():
    env = _TestEnv()
    assert env.query_cost == 1
    assert env.max_queries == 100
