"""검증 패널 점검 (audit 방식).

단위·부호·기간 불일치, 누락, 0·음수 처리, 가정 범위를 점검해
통과/경고/실패와 이유로 돌려준다. 실패도 숨기지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import pandas as pd

Status = Literal["통과", "경고", "실패"]


@dataclass(frozen=True)
class Check:
    """점검 한 건."""

    category: str
    name: str
    status: Status
    reason: str


def check_units(df: pd.DataFrame, rate_cols: Sequence[str] = ("roe",)) -> Check:
    """비율 열에 % 단위로 넣은 값(|x| > 1)이 있으면 실패."""
    bad = [
        f"{t}:{c}={df.at[i, c]}"
        for c in rate_cols
        for i, t in zip(df.index, df["ticker"])
        if pd.notna(df.at[i, c]) and abs(df.at[i, c]) > 1
    ]
    if bad:
        return Check("단위", "비율은 소수(0.09 = 9%)", "실패", f"% 단위 의심 {len(bad)}건: {', '.join(bad[:5])}")
    return Check("단위", "비율은 소수(0.09 = 9%)", "통과", f"{', '.join(rate_cols)} 모두 |값| ≤ 1")


def check_missing(df: pd.DataFrame, cols: Sequence[str] = ("roe", "pbr")) -> Check:
    """필수 값 결측."""
    miss = [f"{t}:{c}" for c in cols for t, v in zip(df["ticker"], df[c]) if pd.isna(v)]
    if miss:
        return Check("누락", "필수 값 결측", "경고", f"결측 {len(miss)}건(판정 불가 처리): {', '.join(miss[:5])}")
    return Check("누락", "필수 값 결측", "통과", f"{len(df)}개사 {', '.join(cols)} 모두 있음")


def check_signs(df: pd.DataFrame) -> list[Check]:
    """PBR ≤ 0(자본잠식)과 ROE ≤ 0 처리."""
    out = []
    nonpos_pbr = df.loc[df["pbr"] <= 0, "ticker"].tolist()
    out.append(
        Check("부호", "PBR ≤ 0", "경고", f"{len(nonpos_pbr)}개사 비교집단에서 제외: {nonpos_pbr[:5]}")
        if nonpos_pbr else Check("부호", "PBR ≤ 0", "통과", "없음")
    )
    nonpos_roe = df.loc[df["roe"] <= 0, "ticker"].tolist()
    out.append(
        Check("0·음수", "ROE ≤ 0 처리", "통과",
              f"{len(nonpos_roe)}개사: 정당 PBR ≤ 0이라 '판정 불가(적자)'로 따로 분류")
        if nonpos_roe else Check("0·음수", "ROE ≤ 0 처리", "통과", "해당 없음")
    )
    return out


def check_assumptions(r: float, g: float, mrp: float | None = None) -> list[Check]:
    """가정 범위 점검. r 5~15%, g 0~4%, g < r."""
    out = []
    out.append(Check("가정", "g < r", "통과" if g < r else "실패", f"r {r:.1%}, g {g:.1%}"))
    out.append(Check("가정", "r 범위 5~15%", "통과" if 0.05 <= r <= 0.15 else "경고", f"r {r:.1%}"))
    out.append(Check("가정", "g 범위 0~4%", "통과" if 0 <= g <= 0.04 else "경고",
                     f"g {g:.1%} (장기 명목 성장률 상한 참고)"))
    if mrp is not None:
        out.append(Check("가정", "MRP 범위 4~8%", "통과" if 0.04 <= mrp <= 0.08 else "경고", f"MRP {mrp:.1%}"))
    return out


def check_consensus_periods(
    entries: Iterable[object], latest_fiscal_end: str
) -> list[Check]:
    """컨센서스 대상 기간이 이미 확정된 실적 기간이면 실패(선행 지표가 아님)."""
    out = []
    latest = date.fromisoformat(latest_fiscal_end)
    for e in entries:
        target = date.fromisoformat(e.target_fiscal_period_end)  # type: ignore[attr-defined]
        label = f"{e.source_name} → {e.target_fiscal_period_end}"  # type: ignore[attr-defined]
        if target <= latest:
            out.append(Check("기간", f"컨센서스 대상 기간: {label}", "실패",
                             f"대상 기간이 확정 실적 기간({latest_fiscal_end}) 이전·같음: 선행 PER에서 제외"))
        else:
            out.append(Check("기간", f"컨센서스 대상 기간: {label}", "통과",
                             f"확정 실적({latest_fiscal_end}) 이후 기간"))
    return out


def check_period_gap(fiscal_end: str, price_date: str, max_months: int = 15) -> Check:
    """재무 기준일과 주가 기준일 차이."""
    f, p = date.fromisoformat(fiscal_end), date.fromisoformat(price_date)
    months = (p.year - f.year) * 12 + (p.month - f.month)
    if months < 0:
        return Check("기간", "재무·주가 기준일", "실패", f"주가 기준일 {price_date}이 재무 기준일 {fiscal_end}보다 앞섬")
    status: Status = "통과" if months <= max_months else "경고"
    return Check("기간", "재무·주가 기준일", status, f"재무 {fiscal_end}, 주가 {price_date} ({months}개월 차이)")


def check_identity(label: str, lhs: float, rhs: float, tol: float = 1e-9) -> Check:
    """계산 항등식 점검."""
    ok = math.isclose(lhs, rhs, rel_tol=tol, abs_tol=tol)
    return Check("계산", label, "통과" if ok else "실패", f"{lhs:.6g} vs {rhs:.6g}")


def summarize(checks: Sequence[Check]) -> dict[str, int]:
    """상태별 건수."""
    out = {"통과": 0, "경고": 0, "실패": 0}
    for c in checks:
        out[c.status] += 1
    return out
