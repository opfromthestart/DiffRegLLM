from abc import ABC, abstractmethod
from collections import namedtuple


class GridEnv(ABC):
    Result = namedtuple("Result", ["observation", "reward", "done"])

    def __init__(self, grid_size: int = 10, query_cost: int = 1, max_queries: int = 100):
        self.grid_size = grid_size
        self.query_cost = query_cost
        self.max_queries = max_queries
        self.queries_used = 0
        self.final_answer = None
        self._state = {}

    @abstractmethod
    def reset(self) -> str:
        ...

    @abstractmethod
    def step(self, action: str) -> tuple[str, float, bool]:
        ...

    @abstractmethod
    def verify(self, answer: str) -> bool:
        ...

    @abstractmethod
    def render(self) -> str:
        ...
