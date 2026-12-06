"""Result record returned by each numerical method."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Result:
    name: str
    method: str
    status: str
    root: float | None
    residual: float | None
    iterations: int
    f_evals: int
    df_evals: int
    history: tuple[float, ...]
    message: str
    true_root: float | None = None
    abs_error: float | None = None
    branch: str | None = None
    post_check: bool = False
    last_step: float | None = None  # stopping quantity seen at the last iteration: |u_n - u_{n-1}| (bisection: half-width)

    @property
    def converged(self) -> bool:
        return self.status == "converged"
