"""정당 배수와 역산 (맥킨지 가치 결정 공식의 자기자본 버전).

- 정당 PBR = (ROE − g) / (r − g)
- 정당 PER = (1 − g/ROE) / (r − g)
- 시장이 가정한 장기 ROE = g + PBR × (r − g)
- PER에서 역산한 성장률 g = (1 − PER·r) / (1/ROE − PER)

비율은 모두 소수(0.09 = 9%)로 받는다. 금융업에도 같은 공식을 쓰므로 업종 인자는 없다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from screener.valuation._types import Source, ValuationResult, resolve_sources

# 경고·사유 문구. 민감도 표와 리포트에서 같은 문구를 쓰도록 상수로 둔다.
REASON_G_GE_R = "g ≥ r: 성장 영구모형의 해가 없음"
REASON_ROE_ZERO = "ROE = 0: 정당 PER을 계산할 수 없음(0으로 나눔)"
REASON_ROE_NONPOSITIVE = "ROE ≤ 0: PER에서 성장률을 역산할 수 없음"
REASON_PER_NONPOSITIVE = "PER ≤ 0: 성장률을 역산할 수 없음"
REASON_PBR_ONE = "PER = 1/ROE(PBR = 1): 성장률이 정해지지 않음"
REASON_SOLUTION_G_GE_R = (
    "역산한 g ≥ r: 유효한 해가 없음(ROE > r인데 PBR < 1, 또는 ROE < r인데 PBR > 1)"
)
WARN_ROE_LT_G = "ROE < g: 성장이 가치를 줄임(정당 PBR < 0 가능)"
WARN_ROE_NEGATIVE = "ROE < 0: 정당 배수 해석 주의"
WARN_PER_NEGATIVE_ROE = "ROE < 0: 정당 PER 해석 불가"
WARN_PBR_NONPOSITIVE = "PBR ≤ 0: 자본잠식 등 확인 필요"


def _unit_warnings(**rates: float) -> list[str]:
    """비율 입력의 절댓값이 1을 넘으면 % 단위로 넣은 것인지 의심하는 경고를 만든다."""
    return [
        f"단위 의심: {name} = {value} (소수가 아닌 % 값일 수 있음)"
        for name, value in rates.items()
        if abs(value) > 1
    ]


def _require_g_lt_r(r: float, g: float) -> None:
    """g ≥ r이면 예외를 낸다."""
    if g >= r:
        raise ValueError(f"{REASON_G_GE_R} (r={r}, g={g})")


def justified_pbr(
    roe: float, r: float, g: float, *, sources: Mapping[str, Source] | None = None
) -> ValuationResult:
    """정당 PBR = (ROE − g) / (r − g).

    Args:
        roe: 장기(정상) ROE, 소수.
        r: 자기자본비용, 소수.
        g: 장기 성장률, 소수.
        sources: 입력별 출처. 지정하지 않은 입력은 "user".

    Raises:
        ValueError: g ≥ r.
    """
    src = resolve_sources(("roe", "r", "g"), sources)
    _require_g_lt_r(r, g)
    warnings = _unit_warnings(roe=roe, r=r, g=g)
    if roe < g:
        warnings.append(WARN_ROE_LT_G)
    if roe < 0:
        warnings.append(WARN_ROE_NEGATIVE)
    value = (roe - g) / (r - g)
    return ValuationResult(value, {"roe": roe, "r": r, "g": g}, src, tuple(warnings))


def justified_per(
    roe: float, r: float, g: float, *, sources: Mapping[str, Source] | None = None
) -> ValuationResult:
    """정당 PER = (1 − g/ROE) / (r − g). 정당 PBR / ROE와 같다.

    ROE = 0이면 value=None과 사유를 돌려준다.

    Raises:
        ValueError: g ≥ r.
    """
    src = resolve_sources(("roe", "r", "g"), sources)
    _require_g_lt_r(r, g)
    inputs = {"roe": roe, "r": r, "g": g}
    warnings = _unit_warnings(roe=roe, r=r, g=g)
    if roe == 0:
        return ValuationResult(None, inputs, src, tuple(warnings), REASON_ROE_ZERO)
    if roe < g:
        warnings.append(WARN_ROE_LT_G)
    if roe < 0:
        warnings.append(WARN_PER_NEGATIVE_ROE)
    value = (1 - g / roe) / (r - g)
    return ValuationResult(value, inputs, src, tuple(warnings))


def implied_roe(
    pbr: float, r: float, g: float, *, sources: Mapping[str, Source] | None = None
) -> ValuationResult:
    """현재 PBR이 정당하려면 필요한 장기 ROE = g + PBR × (r − g).

    Raises:
        ValueError: g ≥ r.
    """
    src = resolve_sources(("pbr", "r", "g"), sources)
    _require_g_lt_r(r, g)
    warnings = _unit_warnings(r=r, g=g)
    if pbr <= 0:
        warnings.append(WARN_PBR_NONPOSITIVE)
    value = g + pbr * (r - g)
    return ValuationResult(value, {"pbr": pbr, "r": r, "g": g}, src, tuple(warnings))


def implied_growth_from_per(
    per: float, roe: float, r: float, *, sources: Mapping[str, Source] | None = None
) -> ValuationResult:
    """현재 PER이 정당하려면 필요한 장기 성장률.

    정당 PER 식 PER = (1 − g/ROE)/(r − g)를 g에 대해 풀면
    g = (1 − PER·r) / (1/ROE − PER).

    해가 없으면 예외 대신 value=None과 사유를 돌려준다:
    ROE ≤ 0, PER ≤ 0, PER = 1/ROE(g 미정), 해 g ≥ r.
    """
    src = resolve_sources(("per", "roe", "r"), sources)
    inputs = {"per": per, "roe": roe, "r": r}
    warnings = _unit_warnings(roe=roe, r=r)

    def _none(reason: str) -> ValuationResult:
        return ValuationResult(None, inputs, src, tuple(warnings), reason)

    if roe <= 0:
        return _none(REASON_ROE_NONPOSITIVE)
    if per <= 0:
        return _none(REASON_PER_NONPOSITIVE)
    denom = 1 / roe - per
    if math.isclose(denom, 0.0, abs_tol=1e-12 * max(1 / roe, per)):
        return _none(REASON_PBR_ONE)
    g = (1 - per * r) / denom
    if g >= r:
        return _none(f"{REASON_SOLUTION_G_GE_R} (g={g:.6g})")
    if roe < g:
        warnings.append(WARN_ROE_LT_G)
    return ValuationResult(g, inputs, src, tuple(warnings))


@dataclass(frozen=True)
class SensitivityGrid:
    """r × g 민감도 표.

    Attributes:
        values: 행 r, 열 g. 해가 없는 칸은 NaN.
        reasons: values와 같은 모양. NaN 칸에는 사유, 값이 있는 칸에는 None.
        warnings: values와 같은 모양. 값이 있는 칸의 경고를 "; "로 이은 문자열(없으면 "").
        func_name: 계산 함수 이름.
        fixed_inputs: r, g 외에 고정한 입력.
    """

    values: pd.DataFrame
    reasons: pd.DataFrame
    warnings: pd.DataFrame
    func_name: str
    fixed_inputs: Mapping[str, float]


def sensitivity_grid(
    func: Callable[..., ValuationResult],
    r_values: Sequence[float],
    g_values: Sequence[float],
    **kwargs: float,
) -> SensitivityGrid:
    """r, g 조합별로 func(r=r, g=g, **kwargs)를 계산한다.

    g ≥ r인 칸은 예외로 표 전체를 멈추지 않고 NaN과 사유를 기록한다.
    func가 value=None을 돌려준 칸도 NaN과 그 사유를 기록한다.
    ROE < g처럼 값은 있으나 경고가 있는 칸은 값을 그대로 두고 warnings에 남긴다.

    Args:
        func: r, g를 키워드 인자로 받고 ValuationResult를 돌려주는 함수
            (justified_pbr, justified_per, implied_roe).
        r_values: 행에 놓을 자기자본비용 값.
        g_values: 열에 놓을 성장률 값.
        **kwargs: func에 넘길 나머지 입력(예: roe=0.10, sources={...}).
    """
    index = pd.Index(list(r_values), name="r")
    columns = pd.Index(list(g_values), name="g")
    n_r, n_g = len(index), len(columns)
    vals = np.full((n_r, n_g), np.nan)
    reason_rows: list[list[str | None]] = [[None] * n_g for _ in range(n_r)]
    warn_rows: list[list[str]] = [[""] * n_g for _ in range(n_r)]

    for i, r in enumerate(index):
        for j, g in enumerate(columns):
            if g >= r:
                reason_rows[i][j] = REASON_G_GE_R
                continue
            res = func(r=r, g=g, **kwargs)
            if res.value is None:
                reason_rows[i][j] = res.reason
            else:
                vals[i, j] = res.value
            warn_rows[i][j] = "; ".join(res.warnings)

    values = pd.DataFrame(vals, index=index, columns=columns)
    # 객체 배열로 만들어 None이 NaN으로 바뀌지 않게 한다.
    reasons = pd.DataFrame(
        np.array(reason_rows, dtype=object), index=index, columns=columns, dtype=object
    )
    warns = pd.DataFrame(
        np.array(warn_rows, dtype=object), index=index, columns=columns, dtype=object
    )

    fixed = {k: v for k, v in kwargs.items() if k != "sources"}
    return SensitivityGrid(values, reasons, warns, func.__name__, fixed)
