"""가치평가 계산 결과의 공통 타입.

모든 계산 결과는 입력값(가정)과 각 입력의 출처를 함께 담는다.
출처는 호출하는 쪽이 `sources` 인자로 넘기고, 넘기지 않은 입력은 ``"user"``로 기록한다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, get_args

Source = Literal["user", "auto", "derived"]
"""입력 출처. user: 사용자 입력, auto: 자동 수집, derived: 다른 계산 결과에서 유도."""

DEFAULT_SOURCE: Source = "user"
_VALID_SOURCES: frozenset[str] = frozenset(get_args(Source))


def resolve_sources(
    input_names: Iterable[str],
    sources: Mapping[str, Source] | None,
) -> Mapping[str, Source]:
    """입력별 출처를 확정한다.

    Args:
        input_names: 함수가 받는 입력 이름.
        sources: 호출하는 쪽이 지정한 출처. 지정하지 않은 입력은 ``"user"``.

    Returns:
        입력 이름 → 출처 (읽기 전용).

    Raises:
        ValueError: 알 수 없는 입력 이름이나 허용되지 않은 출처 값이 있을 때.
    """
    names = list(input_names)
    given = dict(sources or {})
    unknown = set(given) - set(names)
    if unknown:
        raise ValueError(f"알 수 없는 입력 이름의 source: {sorted(unknown)} (허용: {names})")
    bad = {k: v for k, v in given.items() if v not in _VALID_SOURCES}
    if bad:
        raise ValueError(f"허용되지 않은 source 값: {bad} (허용: {sorted(_VALID_SOURCES)})")
    return MappingProxyType({n: given.get(n, DEFAULT_SOURCE) for n in names})


@dataclass(frozen=True)
class ValuationResult:
    """단일 값 계산 결과.

    Attributes:
        value: 계산 값(소수 단위 비율 또는 배수). 해가 없으면 None.
        inputs: 계산에 쓴 입력값.
        sources: 입력별 출처.
        warnings: 값은 있으나 해석에 주의가 필요한 사유.
        reason: value가 None인 이유. value가 있으면 None.
    """

    value: float | None
    inputs: Mapping[str, float]
    sources: Mapping[str, Source]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    reason: str | None = None
