"""ROE 분해(듀퐁).

ROE = 순이익률 × 자산회전율 × 재무레버리지
    = (순이익/매출) × (매출/평균자산) × (평균자산/평균자본)

순이익과 자본은 지배주주 기준, 자산은 연결 총자산이다. 세 요소를 곱하면
지배주주 ROE(= 지배주주 순이익 / 평균 지배주주 자본)가 되어 PER 기준과 맞는다.
평균은 (기초 + 기말) / 2이고, 기초가 없으면 기말 값을 쓰고 경고를 남긴다.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields

from screener.valuation._types import Source, resolve_sources

FACTORS: tuple[str, ...] = ("margin", "turnover", "leverage")
"""분해 요소 이름: 순이익률, 자산회전율, 재무레버리지."""

DEFAULT_NCI_WARN_RATIO = 0.10
"""비지배지분 / 총자본이 이 값을 넘으면 경고."""


@dataclass(frozen=True)
class DupontInput:
    """한 회계연도의 듀퐁 입력. 금액은 같은 통화·단위여야 한다.

    Attributes:
        net_income: 지배주주 귀속 당기순이익.
        revenue: 매출액.
        assets_end: 기말 연결 총자산.
        equity_end: 기말 지배주주 자본.
        assets_begin: 기초 연결 총자산. 없으면 None.
        equity_begin: 기초 지배주주 자본. 없으면 None.
        nci_end: 기말 비지배지분. 없으면 None(비중 점검 생략, 경고).
        nci_begin: 기초 비지배지분. 없으면 None.
    """

    net_income: float
    revenue: float
    assets_end: float
    equity_end: float
    assets_begin: float | None = None
    equity_begin: float | None = None
    nci_end: float | None = None
    nci_begin: float | None = None


@dataclass(frozen=True)
class DupontResult:
    """한 회계연도의 ROE 분해 결과.

    roe가 None이면 계산할 수 없는 입력(reason 참고)이고, 요소 값도 None일 수 있다.
    """

    margin: float | None
    turnover: float | None
    leverage: float | None
    roe: float | None
    avg_assets: float
    avg_equity: float
    nci_ratio: float | None
    inputs: Mapping[str, float | None]
    sources: Mapping[str, Source]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    reason: str | None = None

    def factor_values(self) -> dict[str, float | None]:
        """요소 이름 → 값."""
        return {name: getattr(self, name) for name in FACTORS}


@dataclass(frozen=True)
class DupontChangeResult:
    """전년 대비 ROE 변화와 요소별 기여도.

    contributions의 합은 delta_roe와 같다(Shapley 방식: 세 요소를 바꾸는 순서 6가지의
    순차 대입 기여도를 평균. 순서에 따라 값이 달라지지 않고 순이익이 음수여도 계산된다).
    """

    delta_roe: float | None
    contributions: Mapping[str, float] | None
    prev: DupontResult
    curr: DupontResult
    method: str = "shapley"
    reason: str | None = None


def _average(begin: float | None, end: float, label: str, warnings: list[str]) -> float:
    if begin is None:
        warnings.append(f"기초 {label} 없음: 기말 값으로 평균 대체")
        return end
    return (begin + end) / 2


def dupont(
    x: DupontInput,
    *,
    sources: Mapping[str, Source] | None = None,
    nci_warn_ratio: float = DEFAULT_NCI_WARN_RATIO,
) -> DupontResult:
    """ROE를 순이익률·자산회전율·재무레버리지로 분해한다.

    Args:
        x: 입력 금액.
        sources: 입력 필드별 출처. 지정하지 않은 필드는 "user".
        nci_warn_ratio: 비지배지분 / (지배주주 자본 + 비지배지분)이 이 값을 넘으면
            (기초·기말 중 하나라도) 경고.

    Returns:
        DupontResult. 매출 ≤ 0, 평균자산 ≤ 0, 평균자본 ≤ 0이면 roe=None과 사유.
    """
    src = resolve_sources([f.name for f in fields(DupontInput)], sources)
    inputs = asdict(x)
    warnings: list[str] = []

    avg_assets = _average(x.assets_begin, x.assets_end, "자산", warnings)
    avg_equity = _average(x.equity_begin, x.equity_end, "지배주주 자본", warnings)

    # 비지배지분 비중 점검
    nci_ratio: float | None = None
    if x.nci_end is None and x.nci_begin is None:
        warnings.append("비지배지분 미입력: 비중 점검 생략")
    else:
        ratios = [
            nci / (eq + nci)
            for nci, eq in ((x.nci_begin, x.equity_begin), (x.nci_end, x.equity_end))
            if nci is not None and eq is not None and (eq + nci) > 0
        ]
        if ratios:
            nci_ratio = max(ratios)
            if nci_ratio > nci_warn_ratio:
                warnings.append(
                    f"비지배지분 비중 {nci_ratio:.1%} > {nci_warn_ratio:.0%}: "
                    "지배주주 ROE와 연결 자산 기준 요소의 해석 주의"
                )

    def _fail(reason: str, **partial: float | None) -> DupontResult:
        return DupontResult(
            margin=partial.get("margin"),
            turnover=partial.get("turnover"),
            leverage=partial.get("leverage"),
            roe=None,
            avg_assets=avg_assets,
            avg_equity=avg_equity,
            nci_ratio=nci_ratio,
            inputs=inputs,
            sources=src,
            warnings=tuple(warnings),
            reason=reason,
        )

    if x.revenue <= 0:
        return _fail("매출 ≤ 0: 순이익률·자산회전율을 계산할 수 없음")
    if avg_assets <= 0:
        return _fail("평균자산 ≤ 0: 자산회전율을 계산할 수 없음", margin=x.net_income / x.revenue)
    if avg_equity <= 0:
        return _fail(
            "평균 지배주주 자본 ≤ 0(자본잠식): ROE·재무레버리지를 계산할 수 없음",
            margin=x.net_income / x.revenue,
            turnover=x.revenue / avg_assets,
        )

    margin = x.net_income / x.revenue
    turnover = x.revenue / avg_assets
    leverage = avg_assets / avg_equity
    roe = margin * turnover * leverage
    if x.net_income < 0:
        warnings.append("순이익 < 0: ROE 음수")
    return DupontResult(
        margin, turnover, leverage, roe, avg_assets, avg_equity, nci_ratio,
        inputs, src, tuple(warnings),
    )


def dupont_change(prev: DupontResult, curr: DupontResult) -> DupontChangeResult:
    """전년(prev) 대비 올해(curr) ROE 변화를 세 요소의 기여도로 나눈다.

    두 해 중 하나라도 roe가 None이면 delta_roe=None과 사유를 돌려준다.
    """
    if prev.roe is None or curr.roe is None:
        which = "전년" if prev.roe is None else "올해"
        return DupontChangeResult(None, None, prev, curr, reason=f"{which} ROE 계산 불가")

    p = prev.factor_values()
    c = curr.factor_values()
    perms = list(itertools.permutations(FACTORS))
    contrib = dict.fromkeys(FACTORS, 0.0)
    for order in perms:
        state = dict(p)
        before = math.prod(state.values())
        for name in order:
            state[name] = c[name]
            after = math.prod(state.values())
            contrib[name] += after - before
            before = after
    contrib = {k: v / len(perms) for k, v in contrib.items()}
    return DupontChangeResult(curr.roe - prev.roe, contrib, prev, curr)
