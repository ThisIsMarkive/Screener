"""리포트에 들어갈 계산 결과를 한곳에 모은다.

계산은 모두 엔진 함수(valuation·screening·consensus)로 하고, 여기서는 결과를 묶기만 한다.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from screener import sample
from screener.consensus.store import ComparisonKey, ConsensusAverage, ConsensusStore, forward_per
from screener.screening.classify import ScreeningResult, classify, headline, load_config
from screener.valuation.dupont import DupontChangeResult, DupontInput, DupontResult, dupont, dupont_change
from screener.valuation.multiples import (
    SensitivityGrid,
    implied_roe,
    justified_pbr,
    justified_per,
    sensitivity_grid,
)
from screener.validation import (
    Check,
    check_assumptions,
    check_consensus_periods,
    check_identity,
    check_missing,
    check_period_gap,
    check_signs,
    check_units,
)

THESIS_FIELDS = ("claim", "supporting", "opposing", "change_conditions", "next_review")

NOT_CONNECTED = "미연결(예시 데이터)"
DATA_SOURCES: list[dict[str, str]] = [
    {"item": "주가·시가총액", "source": "KRX (pykrx)", "basis": "기준일 종가", "check": "KRX 공시 종가와 대조", "status": NOT_CONNECTED},
    {"item": "재무제표", "source": "DART OpenAPI, 연결·지배주주", "basis": "사업보고서, 공시일 기록", "check": "공시 원문과 수기 대조", "status": NOT_CONNECTED},
    {"item": "업종 분류", "source": "KRX 업종", "basis": "기준월", "check": "업종당 15개사 미만이면 상위 업종으로 비교", "status": NOT_CONNECTED},
    {"item": "무위험금리", "source": "한국은행 ECOS 국고채 10년", "basis": "기준일", "check": "—", "status": NOT_CONNECTED},
    {"item": "일회성 손익", "source": "DART 주석, 분류 후 사람 검수", "basis": "사업보고서", "check": "분류 결과 표본 검수", "status": NOT_CONNECTED},
    {"item": "컨센서스", "source": "사용자 입력 (data/private)", "basis": "전망 기준일(없으면 입력일)", "check": "출처별로 따로 보관", "status": NOT_CONNECTED},
    {"item": "r, g", "source": "사용자 가정", "basis": "리포트 상단", "check": "민감도 표로 확인", "status": NOT_CONNECTED},
]
"""데이터 출처 표. 실데이터 연결 전이라 모두 '미연결(예시 데이터)'."""


@dataclass(frozen=True)
class ReportContext:
    """리포트 한 벌의 데이터."""

    title: str
    as_of: str
    is_sample: bool
    note: str
    r: float
    g: float
    screening: ScreeningResult
    headline_screen: str
    regression: tuple[float, float]  # (절편, 기울기): PBR = b0 + b1·ROE
    company: dict[str, Any]
    headline_company: str
    implied_grid: SensitivityGrid
    normalization: list[tuple[str, float, str]]
    five_year: pd.DataFrame
    dupont_years: dict[int, DupontResult]
    dupont_change: DupontChangeResult
    dupont_years_normal: dict[int, DupontResult]
    dupont_change_normal: DupontChangeResult
    data_sources: list[dict[str, str]]
    consensus_rows: list[dict[str, Any]]
    consensus_by_type: dict[str, ConsensusAverage]
    consensus_mixed: ConsensusAverage | None
    checks: list[Check]
    thesis: dict[str, Any] | None
    thesis_path: str


def load_thesis(ticker: str, base_dir: str | Path = "data/private/thesis") -> dict[str, Any] | None:
    """투자 논제 파일(data/private/thesis/{ticker}.yaml)을 읽는다. 없으면 None."""
    p = Path(base_dir) / f"{ticker}.yaml"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    unknown = set(data) - set(THESIS_FIELDS)
    if unknown:
        raise ValueError(f"{p}: 알 수 없는 논제 항목 {sorted(unknown)}")
    return {k: data.get(k) for k in THESIS_FIELDS}


def build_sample_context(thesis_dir: str | Path = "data/private/thesis") -> ReportContext:
    """예시 데이터로 리포트 데이터를 만든다."""
    r, g = sample.SAMPLE_R, sample.SAMPLE_G
    df = sample.screening_frame()
    screen = classify(df, r, g, load_config())
    b1, b0 = np.polyfit(df["roe"], df["pbr"], 1)

    c = dict(sample.COMPANY)
    jp = justified_pbr(c["normal_roe"], r, g)
    jpe = justified_per(c["normal_roe"], r, g)
    impl = implied_roe(c["pbr"], r, g, sources={"pbr": "auto"})
    c.update(
        justified_pbr=jp.value,
        justified_per=jpe.value,
        implied_roe=impl.value,
        per_normal=c["market_cap"] / c["net_income_normal"],
        per_reported=c["market_cap"] / c["net_income_reported"],
    )
    headline_company = (
        f"{c['name']}: PBR {c['pbr']:.2f}배, 정당 PBR {jp.value:.2f}배. "
        f"시장은 장기 ROE {impl.value * 100:.1f}%를 가정한다"
    )
    grid = sensitivity_grid(implied_roe, [0.07, 0.08, 0.09, 0.10, 0.11],
                            [0.0, 0.01, 0.02, 0.03, 0.04], pbr=c["pbr"])

    fy = pd.DataFrame(sample.FIVE_YEAR, columns=["year", "revenue", "operating_income",
                                                 "net_income", "net_income_normal"])
    fy["equity"] = fy["year"].map(sample.equity_for_year)
    fy["normal_roe"] = fy["net_income_normal"] / fy["equity"]

    def dp(year: int, ni_col: str = "net_income") -> DupontResult:
        row = fy.set_index("year").loc[year]
        return dupont(
            DupontInput(
                net_income=row[ni_col], revenue=row["revenue"],
                assets_end=sample.TOTAL_ASSETS[year], equity_end=sample.equity_for_year(year),
                assets_begin=sample.TOTAL_ASSETS[year - 1], equity_begin=sample.equity_for_year(year - 1),
                nci_end=sample.NCI[year], nci_begin=sample.NCI[year - 1],
            )
        )

    dps = {2024: dp(2024), 2025: dp(2025)}
    dchg = dupont_change(dps[2024], dps[2025])
    dps_n = {y: dp(y, "net_income_normal") for y in (2024, 2025)}
    dchg_n = dupont_change(dps_n[2024], dps_n[2025])

    # 컨센서스: 예시 입력은 임시 저장소에 넣어 계산한다(data/private를 건드리지 않음)
    with tempfile.TemporaryDirectory() as tmp:
        store = ConsensusStore(Path(tmp) / "consensus.csv")
        for name, stype, entered, target, value in [*sample.CONSENSUS, sample.CONSENSUS_INTENTIONAL_ERROR]:
            store.add(ticker=c["ticker"], metric="net_income", target_fiscal_period_end=target,
                      value=value, source_name=name, source_type=stype, entered_at=entered)
        key = ComparisonKey(c["ticker"], "net_income", "2027-12-31")
        as_of = "2026-11-30"
        latest = store.latest_by_source(key, as_of)
        rows = [
            {"source": e.source_name, "source_type": e.source_type, "entered_at": e.entered_at,
             "basis_date": e.basis_date, "date_fallback": e.basis_date_fallback,
             "target": e.target_fiscal_period_end, "value": e.value,
             "forward_per": forward_per(c["market_cap"], e.value).value}
            for e in latest
        ]
        by_type = store.averages_by_type(key, as_of)
        mixed = store.average(key, as_of, mixed=True)
        all_entries = store.entries(c["ticker"])

    checks: list[Check] = [
        check_units(df),
        check_missing(df),
        *check_signs(df),
        *check_assumptions(r, g),
        check_period_gap(c["fiscal_year_end"], sample.SAMPLE_AS_OF),
        *check_consensus_periods(all_entries, c["fiscal_year_end"]),
        check_identity("정당 PER = 정당 PBR / ROE", jpe.value, jp.value / c["normal_roe"]),
        check_identity(
            "듀퐁 세 요소의 곱 = ROE (2025)",
            dps[2025].margin * dps[2025].turnover * dps[2025].leverage, dps[2025].roe,
        ),
    ]

    return ReportContext(
        title=f"{sample.SAMPLE_SECTOR} 업종 스크리닝 리포트",
        as_of=sample.SAMPLE_AS_OF,
        is_sample=True,
        note=sample.SAMPLE_NOTE,
        r=r, g=g,
        screening=screen,
        headline_screen=headline(screen),
        regression=(float(b0), float(b1)),
        company=c,
        headline_company=headline_company,
        implied_grid=grid,
        normalization=sample.NORMALIZATION_STEPS,
        five_year=fy,
        dupont_years=dps,
        dupont_change=dchg,
        dupont_years_normal=dps_n,
        dupont_change_normal=dchg_n,
        data_sources=DATA_SOURCES,
        consensus_rows=rows,
        consensus_by_type=by_type,
        consensus_mixed=mixed,
        checks=checks,
        thesis=load_thesis(c["ticker"], thesis_dir),
        thesis_path=str(Path(thesis_dir) / f"{c['ticker']}.yaml"),
    )
