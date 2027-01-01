"""Wire contracts. JSON objects survive spawn and checkpoint round trips exactly."""

from dataclasses import dataclass

Scalar = bool | int | float | str
Candidate = dict[str, Scalar]
Pair = tuple[float, float]


@dataclass(frozen=True)
class Gene:
    name: str
    kind: str  # bool, int, float, choice
    default: Scalar
    low: float = 0
    high: float = 1
    choices: tuple[Scalar, ...] = ()
    when: tuple[str, Scalar] | None = None


@dataclass(frozen=True)
class Point:
    candidate: Candidate
    fitness: Pair  # direction specified separately; higher for both real fitness values
