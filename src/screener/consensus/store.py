"""컨센서스 입력 저장소.

컨센서스는 자동 수집하지 않고 사용자가 입력한다. 입력은 비공개 계층
``data/private/consensus.csv``(git 제외)에 CSV로 저장한다.

규칙:
- 대상 기간은 상대 표기(+1y)가 아니라 대상 회계연도 말일로 저장한다.
- 비교·평균은 비교 키(종목, 지표, 대상 기간, 기간 유형, 통화, 단위, 연결/별도, 지배주주/전체,
  EPS 정의)가 같은 입력끼리만 한다.
- 각 입력의 시점은 전망 기준일(estimate_as_of)을 우선 쓰고, 모르면("unknown") 입력일(entered_at)로
  대체한다. 대체 여부는 결과에 표시한다.
- 평균은 기준일(as_of)까지의 값 중 출처별 최신값 하나만 쓰고 "선택 입력 평균"으로 표시한다.
  출처 유형(market_aggregate / single_broker / own_view)이 섞이면 사용자가 mixed=True로
  명시할 때만 평균한다. 입력 건수를 추정 기관 수로 쓰지 않는다.
- 같은 출처의 전망 변화는 같은 비교 키 안에서만 계산한다.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Literal, get_args

from collections.abc import Mapping

from screener.valuation._types import Source, ValuationResult, resolve_sources

DEFAULT_PATH = Path("data/private/consensus.csv")

Metric = Literal["net_income", "eps", "operating_income"]
PeriodType = Literal["annual", "quarter"]
SourceType = Literal["market_aggregate", "single_broker", "own_view"]
Consolidation = Literal["consolidated", "separate"]
OwnerBasis = Literal["owner", "total"]

AVERAGE_LABEL = "선택 입력 평균"
UNKNOWN = "unknown"

_ENUMS = {
    "metric": get_args(Metric),
    "period_type": get_args(PeriodType),
    "source_type": get_args(SourceType),
    "consolidation": get_args(Consolidation),
    "owner_basis": get_args(OwnerBasis),
}


@dataclass(frozen=True)
class ComparisonKey:
    """서로 비교·평균할 수 있는 입력의 조건."""

    ticker: str
    metric: str
    target_fiscal_period_end: str
    period_type: str = "annual"
    currency: str = "KRW"
    unit: str = "KRW"
    consolidation: str = "consolidated"
    owner_basis: str = "owner"
    eps_basis: str = "reported"


@dataclass(frozen=True)
class ConsensusEntry:
    """컨센서스 입력 한 건.

    Attributes:
        id: 저장소가 붙이는 ID.
        ticker: 종목 코드.
        metric: net_income / eps / operating_income.
        target_fiscal_period_end: 대상 회계기간 말일(YYYY-MM-DD).
        period_type: annual / quarter.
        value: 예상값.
        currency: 통화(예: KRW).
        unit: 금액 단위(예: KRW, KRW_100M). 다른 단위끼리는 평균하지 않는다.
        source_name: 출처 이름(예: "증권사 A 리포트").
        source_url: 출처 링크(없으면 "").
        source_type: market_aggregate / single_broker / own_view.
        estimate_as_of: 전망 기준일(YYYY-MM-DD) 또는 "unknown".
        entered_at: 입력일(YYYY-MM-DD).
        consolidation: consolidated / separate.
        owner_basis: owner(지배주주) / total(전체).
        eps_basis: 원천이 표기한 이익 정의(예: reported, normalized).
        analyst_count: 원천이 제공한 추정 기관 수. 없으면 None(입력 건수로 대체 금지).
        supersedes: 이 입력이 정정하는 이전 입력 ID. 없으면 None.
        note: 메모.
    """

    id: str
    ticker: str
    metric: str
    target_fiscal_period_end: str
    value: float
    source_name: str
    source_type: str
    entered_at: str
    period_type: str = "annual"
    currency: str = "KRW"
    unit: str = "KRW"
    source_url: str = ""
    estimate_as_of: str = UNKNOWN
    consolidation: str = "consolidated"
    owner_basis: str = "owner"
    eps_basis: str = "reported"
    analyst_count: int | None = None
    supersedes: str | None = None
    note: str = ""

    @property
    def basis_date(self) -> str:
        """시점 판단에 쓰는 날짜: estimate_as_of, 모르면 entered_at."""
        return self.entered_at if self.estimate_as_of == UNKNOWN else self.estimate_as_of

    @property
    def basis_date_fallback(self) -> bool:
        """estimate_as_of를 몰라 entered_at으로 대체했는지."""
        return self.estimate_as_of == UNKNOWN

    @property
    def key(self) -> ComparisonKey:
        """비교 키."""
        return ComparisonKey(
            self.ticker, self.metric, self.target_fiscal_period_end, self.period_type,
            self.currency, self.unit, self.consolidation, self.owner_basis, self.eps_basis,
        )


_FIELD_NAMES = [f.name for f in fields(ConsensusEntry)]


def _check_date(name: str, v: str, allow_unknown: bool = False) -> None:
    if allow_unknown and v == UNKNOWN:
        return
    try:
        date.fromisoformat(v)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name}는 YYYY-MM-DD 형식이어야 함: {v!r}") from e


def _validate(e: ConsensusEntry) -> None:
    for name, allowed in _ENUMS.items():
        if getattr(e, name) not in allowed:
            raise ValueError(f"{name} 값 {getattr(e, name)!r}는 허용되지 않음(허용: {allowed})")
    _check_date("target_fiscal_period_end", e.target_fiscal_period_end)
    _check_date("entered_at", e.entered_at)
    _check_date("estimate_as_of", e.estimate_as_of, allow_unknown=True)
    if not isinstance(e.value, (int, float)) or not math.isfinite(e.value):
        raise ValueError(f"value가 유한한 수가 아님: {e.value!r}")
    if e.analyst_count is not None and e.analyst_count < 1:
        raise ValueError(f"analyst_count는 1 이상 또는 None: {e.analyst_count}")
    if not e.ticker or not e.source_name:
        raise ValueError("ticker와 source_name은 비울 수 없음")


@dataclass(frozen=True)
class ConsensusAverage:
    """선택 입력 평균.

    Attributes:
        value: 평균값. 대상 입력이 없으면 None.
        label: 표시 이름("선택 입력 평균" + 유형).
        key: 비교 키.
        as_of: 기준일.
        source_types: 평균에 포함한 출처 유형.
        entries: 평균에 쓴 입력(출처별 최신값 하나씩).
        n_sources: 평균에 쓴 출처 수(추정 기관 수가 아님).
        mixed: 서로 다른 출처 유형을 섞었는지.
        date_fallback_sources: 전망 기준일을 몰라 입력일로 시점을 대체한 출처.
    """

    value: float | None
    label: str
    key: ComparisonKey
    as_of: str
    source_types: tuple[str, ...]
    entries: tuple[ConsensusEntry, ...]
    n_sources: int
    mixed: bool
    date_fallback_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Revision:
    """같은 출처·같은 비교 키 안의 전망 변화 한 건."""

    entry: ConsensusEntry
    previous_value: float | None
    change: float | None
    change_pct: float | None


class ConsensusStore:
    """CSV 기반 컨센서스 입력 저장소.

    Args:
        path: CSV 경로. 없으면 첫 저장 때 만든다.
    """

    def __init__(self, path: str | Path = DEFAULT_PATH) -> None:
        self.path = Path(path)
        self._entries: dict[str, ConsensusEntry] = {}
        if self.path.exists():
            self._load()

    # --- 입출력 -----------------------------------------------------------
    def _load(self) -> None:
        with open(self.path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                e = ConsensusEntry(
                    **{
                        **row,
                        "value": float(row["value"]),
                        "analyst_count": int(row["analyst_count"]) if row["analyst_count"] else None,
                        "supersedes": row["supersedes"] or None,
                    }
                )
                self._entries[e.id] = e

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=_FIELD_NAMES)
            w.writeheader()
            for e in self._entries.values():
                row = asdict(e)
                row["analyst_count"] = "" if e.analyst_count is None else e.analyst_count
                row["supersedes"] = e.supersedes or ""
                w.writerow(row)

    # --- 추가·삭제·조회 -----------------------------------------------------
    def add(self, **kwargs: object) -> ConsensusEntry:
        """입력을 추가하고 저장한다. id는 저장소가 붙인다."""
        if "id" in kwargs:
            raise ValueError("id는 저장소가 붙임")
        next_id = max((int(i) for i in self._entries), default=0) + 1
        e = ConsensusEntry(id=f"{next_id:06d}", **kwargs)  # type: ignore[arg-type]
        _validate(e)
        if e.supersedes is not None:
            prev = self._entries.get(e.supersedes)
            if prev is None:
                raise ValueError(f"supersedes 대상 없음: {e.supersedes}")
            if prev.key != e.key or prev.source_name != e.source_name:
                raise ValueError("정정 입력은 원래 입력과 출처·비교 키가 같아야 함")
        self._entries[e.id] = e
        self._save()
        return e

    def delete(self, entry_id: str) -> None:
        """입력을 삭제한다. 다른 입력이 정정 대상으로 가리키면 삭제하지 않는다."""
        if entry_id not in self._entries:
            raise KeyError(entry_id)
        refs = [e.id for e in self._entries.values() if e.supersedes == entry_id]
        if refs:
            raise ValueError(f"정정 입력 {refs}가 가리키므로 삭제할 수 없음")
        del self._entries[entry_id]
        self._save()

    def get(self, entry_id: str) -> ConsensusEntry:
        """ID로 입력을 찾는다."""
        return self._entries[entry_id]

    def entries(self, ticker: str | None = None) -> list[ConsensusEntry]:
        """입력 목록(입력일·ID 순)."""
        out = [e for e in self._entries.values() if ticker is None or e.ticker == ticker]
        return sorted(out, key=lambda e: (e.entered_at, e.id))

    def keys(self, ticker: str) -> list[ComparisonKey]:
        """종목의 비교 키 목록."""
        return list(dict.fromkeys(e.key for e in self.entries(ticker)))

    def history(self, key: ComparisonKey, source_name: str | None = None) -> list[ConsensusEntry]:
        """같은 비교 키의 입력 이력(입력일 순). source_name을 주면 그 출처만."""
        return [
            e for e in self.entries(key.ticker)
            if e.key == key and (source_name is None or e.source_name == source_name)
        ]

    # --- 최신값·평균·전망 변화 ----------------------------------------------
    def latest_by_source(self, key: ComparisonKey, as_of: str) -> list[ConsensusEntry]:
        """기준일까지의 값 중 출처별 최신값(정정된 입력은 제외).

        시점은 각 입력의 basis_date(estimate_as_of, 모르면 entered_at)로 판단한다.
        """
        _check_date("as_of", as_of)
        visible = sorted(
            (e for e in self.history(key) if e.basis_date <= as_of),
            key=lambda e: (e.basis_date, e.entered_at, e.id),
        )
        superseded = {e.supersedes for e in visible if e.supersedes}
        latest: dict[str, ConsensusEntry] = {}
        for e in visible:
            if e.id in superseded:
                continue
            latest[e.source_name] = e  # 시점 순으로 정렬했으므로 마지막이 최신
        return sorted(latest.values(), key=lambda e: (e.source_type, e.source_name))

    def average(
        self,
        key: ComparisonKey,
        as_of: str,
        *,
        source_types: Sequence[str] | None = None,
        mixed: bool = False,
    ) -> ConsensusAverage:
        """선택 입력 평균.

        Args:
            key: 비교 키. 키가 다른 입력은 포함하지 않는다.
            as_of: 기준일. basis_date가 이 날 이전·같은 값만 쓴다.
            source_types: 포함할 출처 유형. None이면 기준일에 있는 유형 전체.
            mixed: 출처 유형이 둘 이상일 때 섞어서 평균할지. False인데 섞이면 ValueError.
        """
        latest = self.latest_by_source(key, as_of)
        if source_types is not None:
            bad = set(source_types) - set(_ENUMS["source_type"])
            if bad:
                raise ValueError(f"알 수 없는 source_type: {sorted(bad)}")
            latest = [e for e in latest if e.source_type in source_types]
        types = tuple(sorted({e.source_type for e in latest}))
        if len(types) > 1 and not mixed:
            raise ValueError(
                f"출처 유형이 섞여 있음 {types}: source_types로 하나를 고르거나 mixed=True로 명시"
            )
        value = sum(e.value for e in latest) / len(latest) if latest else None
        label = AVERAGE_LABEL + (f" (혼합: {', '.join(types)})" if len(types) > 1 else
                                 f" ({types[0]})" if types else "")
        fallback = tuple(e.source_name for e in latest if e.basis_date_fallback)
        return ConsensusAverage(value, label, key, as_of, types, tuple(latest), len(latest),
                                len(types) > 1, fallback)

    def averages_by_type(self, key: ComparisonKey, as_of: str) -> dict[str, ConsensusAverage]:
        """출처 유형별 선택 입력 평균."""
        types = sorted({e.source_type for e in self.latest_by_source(key, as_of)})
        return {t: self.average(key, as_of, source_types=[t]) for t in types}

    def revisions(self, key: ComparisonKey, source_name: str) -> list[Revision]:
        """같은 출처·같은 비교 키 안의 전망 변화(정정된 입력은 제외)."""
        hist = sorted(self.history(key, source_name), key=lambda e: (e.basis_date, e.entered_at, e.id))
        superseded = {e.supersedes for e in hist if e.supersedes}
        out: list[Revision] = []
        prev: float | None = None
        for e in hist:
            if e.id in superseded:
                continue
            chg = None if prev is None else e.value - prev
            pct = None if prev in (None, 0) else chg / abs(prev)  # type: ignore[operator]
            out.append(Revision(e, prev, chg, pct))
            prev = e.value
        return out


def forward_per(
    market_cap: float, expected_net_income: float, *, sources: Mapping[str, Source] | None = None
) -> ValuationResult:
    """선행 PER = 시가총액 / 예상 지배주주 순이익. 예상 이익 ≤ 0이면 None."""
    inputs = {"market_cap": market_cap, "expected_net_income": expected_net_income}
    src = resolve_sources(inputs, sources)
    if expected_net_income <= 0:
        return ValuationResult(None, inputs, src, (), "예상 순이익 ≤ 0: 선행 PER 의미 없음")
    return ValuationResult(market_cap / expected_net_income, inputs, src)


def forward_per_from_eps(
    price: float, expected_eps: float, *, sources: Mapping[str, Source] | None = None
) -> ValuationResult:
    """선행 PER = 주가 / 예상 EPS. 예상 EPS ≤ 0이면 None."""
    inputs = {"price": price, "expected_eps": expected_eps}
    src = resolve_sources(inputs, sources)
    if expected_eps <= 0:
        return ValuationResult(None, inputs, src, (), "예상 EPS ≤ 0: 선행 PER 의미 없음")
    return ValuationResult(price / expected_eps, inputs, src)


def with_value(entry: ConsensusEntry, value: float) -> dict[str, object]:
    """정정 입력용 인자: 기존 입력을 복사하고 값과 supersedes만 바꾼다(id·입력일 제외)."""
    d = asdict(replace(entry, value=value))
    d.pop("id")
    d["supersedes"] = entry.id
    return d

