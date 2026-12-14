"""Early stopping utility with state serialization for resumable training."""

from __future__ import annotations

from typing import Any, Dict


class EarlyStopping:
    """Monitors a validation metric and triggers stopping after patience epochs without improvement."""

    def __init__(self, patience: int = 6, min_delta: float = 1e-4, mode: str = "max") -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, value: float) -> bool:
        """Update state with latest validation score; returns True if value improved."""
        if self.best_score is None:
            self.best_score = value
            self.counter = 0
            return True

        improved = (
            value > self.best_score + self.min_delta
            if self.mode == "max"
            else value < self.best_score - self.min_delta
        )
        if improved:
            self.best_score = value
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best_score": self.best_score,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.best_score = state.get("best_score")
        self.counter = int(state.get("counter", 0))
        self.should_stop = bool(state.get("should_stop", False))
