"""실데이터 리포트 데이터.

입력은 스크리닝 산출물(``output/screening/{universe}_{as_of}/``)이다. 판정은 그 CSV의 ROE·PBR·PER과
assumptions.yaml의 r·g·임계값으로 엔진(classify)을 다시 돌려 만들고, 결과가 CSV 판정과 같은지 점검한다.
기업 페이지는 ``report.company``가 계산한다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from screener.pipeline.sector_snapshot import group_medians
from screener.report.company import CompanyAnalysis
from screener.screening.classify import VERDICT_CANDIDATE, ScreeningConfig, ScreeningResult, classify, headline
from screener.screening.universe import Universe, load_universe
from screener.validation import Check

REPORT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "report.yaml"
CONNECTED = "연결"
MANUAL = "수기 입력(출처·기준일)"
VERDICT_COLUMNS = ("verdict", "below_median", "justified_pbr", "ratio", "reason")
EXTRA_COLUMNS = ("group", "universe_flags", "cosmetics_share", "not_computable", "issues", "market_cap",
                 "price", "price_date", "rcept_no", "filed_at", "consolidation")


@dataclass(frozen=True)
class ScreeningOutput:
    """산출물 묶음."""

    directory: str
    table: pd.DataFrame
    assumptions: Mapping[str, Any]
    checks: tuple[Check, ...]
    group_medians: pd.DataFrame


@dataclass(frozen=True)
class LiveReportContext:
    """실데이터 리포트 한 벌."""

    title: str
    as_of: str
    basis_period: str
    sector: str
    screening_dir: str
    assumptions: Mapping[str, Any]
    r: float
    g: float
    screening: ScreeningResult
    headline_screen: str
    regression: tuple[float, float]
    group_medians: pd.DataFrame
    excluded: tuple[Mapping[str, str], ...]
    classification: pd.DataFrame
    verdict_grid: pd.DataFrame
    company: CompanyAnalysis | None
    data_sources: tuple[Mapping[str, str], ...]
    checks: tuple[Check, ...]
    breakeven: BreakevenR | None = None
    """첫 후보가 나오는 r(표시 전용, 판정에는 쓰지 않음)."""
    groups: tuple[str, ...] = ()
    """대상 목록의 그룹(표시 순서). 산점도 모양을 이 순서로 정한다."""
    min_share: float | None = None
    """대상 목록의 업종 관련 매출 비중 하한. 예외 포함 표시 문구에 쓴다."""
    revenue_scope: Mapping[str, Any] | None = None
    """업종 관련 매출 범위(포함·제외 기준)."""
    pbr_axis_cap: float = 10.0
    is_sample: bool = False

    @property
    def fiscal_year(self) -> int:
        return int(self.assumptions["fiscal_year"])


def load_report_config(path: str | Path = REPORT_CONFIG) -> dict[str, Any]:
    """기본 입력(스크리닝 산출물 폴더, 기업 페이지 종목)."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_screening_output(directory: str | Path) -> ScreeningOutput:
    """산출물 폴더를 읽는다(screening.csv, assumptions.yaml, checks.csv, group_medians.csv).

    Raises:
        FileNotFoundError: 파일이 없을 때.
    """
    d = Path(directory)
    table = pd.read_csv(d / "screening.csv", dtype={"ticker": str, "rcept_no": str})
    table["ticker"] = table["ticker"].str.zfill(6)
    for col in ("flags", "universe_flags", "not_computable", "issues"):
        if col in table:
            table[col] = table[col].fillna("")
    assumptions = yaml.safe_load((d / "assumptions.yaml").read_text(encoding="utf-8"))
    ck = pd.read_csv(d / "checks.csv").fillna("")
    checks = tuple(Check(r.category, r.name, r.status, r.reason) for r in ck.itertuples())
    gm = pd.read_csv(d / "group_medians.csv")
    return ScreeningOutput(str(d), table, assumptions, checks, gm)


def _config(a: Mapping[str, Any]) -> ScreeningConfig:
    t = a["thresholds"]
    return ScreeningConfig(candidate_ratio=float(t["candidate_ratio"]), justified_ratio=float(t["justified_ratio"]),
                           min_peers=int(t["min_peers"]))


def reclassify(out: ScreeningOutput, r: float | None = None, g: float | None = None) -> ScreeningResult:
    """CSV의 지표로 판정을 다시 계산한다(r·g를 주면 그 값으로)."""
    a = out.assumptions
    r = float(a["cost_of_equity"]["r"]) if r is None else r
    g = float(a["g"]["value"]) if g is None else g
    cols = ["ticker", "name", "sector", "roe", "pbr", "per"] + (["flags"] if "flags" in out.table else [])
    return classify(out.table[cols], r=r, g=g, config=_config(a), sources={"r": "user", "g": "user"})


def verdict_grid(out: ScreeningOutput, r_values: Sequence[float], g_values: Sequence[float]) -> pd.DataFrame:
    """r × g 칸별 판정 건수(dict). g ≥ r 칸은 None."""
    cells = {}
    for r in r_values:
        cells[r] = {g: (dict(reclassify(out, r, g).counts()) if g < r else None) for g in g_values}
    return pd.DataFrame(cells).T.rename_axis(index="r", columns="g")


@dataclass(frozen=True)
class BreakevenR:
    """첫 후보가 나오는 자기자본비용 r(손익분기 할인율). 판정 규칙·g·데이터는 그대로 두고 r만 낮춘다.

    Attributes:
        r: 이 값 미만이면 첫 후보가 나온다. 현재 이미 후보가 있거나 g 위에서 후보가 나올 수 없으면 None.
        tickers, names: 그 r에서 처음 후보가 되는 회사.
        roe, pbr: 그 회사들의 ROE·PBR.
        current_r, g: 현재 가정.
        reason: r이 None일 때 사유.
    """

    r: float | None
    tickers: tuple[str, ...]
    names: tuple[str, ...]
    roe: tuple[float, ...]
    pbr: tuple[float, ...]
    current_r: float
    g: float
    reason: str | None = None
    groups: tuple[str, ...] = ()

    def sentence(self) -> str:
        """결론 문장 아래 한 줄."""
        if self.r is None:
            return f"첫 후보가 나오는 r: 해당 없음({self.reason})"
        grp = self.groups or ("",) * len(self.names)
        who = ", ".join(f"{n}({gr + ', ' if gr else ''}ROE {roe:.1%}, PBR {pbr:.2f}배)"
                        for n, gr, roe, pbr in zip(self.names, grp, self.roe, self.pbr))
        return (f"판정 규칙·g {self.g:.0%}를 그대로 두고 r만 낮추면, r이 {self.r:.2%} 미만일 때 첫 후보가 나온다: "
                f"{who}. 현재 r {self.current_r:.2%}")


def breakeven_r(out: ScreeningOutput) -> BreakevenR:
    """첫 후보가 나오는 r. 후보 조건 실제/정당 PBR < candidate_ratio를 r로 풀면 회사별로
    r_i = g + candidate_ratio × (ROE − g) / PBR. 이 값이 큰 회사부터 엔진으로 다시 판정해 확인한다(r_i 바로 아래에서
    후보이고 바로 위에서는 후보가 아님). 판정 규칙은 바꾸지 않는다.
    """
    a = out.assumptions
    r0, g = float(a["cost_of_equity"]["r"]), float(a["g"]["value"])
    cur = reclassify(out)
    t = cur.table
    if (t["verdict"] == VERDICT_CANDIDATE).any():
        return BreakevenR(None, (), (), (), (), r0, g, "현재 가정에서 이미 후보가 있음")
    k = cur.config.candidate_ratio
    pool = t[t["below_median"].astype(bool) & t["roe"].notna() & t["pbr"].notna() & (t["roe"] > g) & (t["pbr"] > 0)]
    r_i = (g + k * (pool["roe"] - g) / pool["pbr"]).sort_values(ascending=False)
    eps = 1e-9
    for r_star in dict.fromkeys(r_i.round(12)):
        if r_star <= g + eps:
            break
        below = reclassify(out, r_star - eps, g).table.set_index("ticker")
        above = reclassify(out, r_star + eps, g).table.set_index("ticker")
        hit = [tk for tk in r_i[r_i.round(12) == r_star].index.map(t["ticker"])
               if below.at[tk, "verdict"] == VERDICT_CANDIDATE and above.at[tk, "verdict"] != VERDICT_CANDIDATE]
        if hit:
            rows = t.set_index("ticker").loc[hit]
            grp = out.table.set_index("ticker")["group"] if "group" in out.table else None
            return BreakevenR(float(r_star), tuple(hit), tuple(rows["name"]), tuple(rows["roe"]), tuple(rows["pbr"]), r0, g,
                              groups=tuple(str(grp[tk]) for tk in hit) if grp is not None else ())
    return BreakevenR(None, (), (), (), (), r0, g, f"r > g {g:.0%} 범위에서 후보가 되는 회사 없음")


def _verdict_check(out: ScreeningOutput, res: ScreeningResult) -> Check:
    a = out.table.set_index("ticker")["verdict"]
    b = res.table.set_index("ticker")["verdict"]
    diff = [t for t in a.index if a[t] != b.get(t)]
    if diff:
        return Check("리포트", "판정 재현(스크리닝 CSV)", "실패", f"CSV와 다른 판정: {diff}")
    counts = ", ".join(f"{k} {v}" for k, v in res.counts().items())
    return Check("리포트", "판정 재현(스크리닝 CSV)", "통과", f"{len(a)}개사 판정이 CSV와 같음({counts})")


def _medians_check(csv: pd.DataFrame, recomputed: pd.DataFrame) -> Check:
    a, b = csv.set_index("group"), recomputed.set_index("group")
    bad = [gname for gname in a.index if gname not in b.index or any(
        not (math.isclose(a.at[gname, c], b.at[gname, c], rel_tol=1e-9)
             or (pd.isna(a.at[gname, c]) and pd.isna(b.at[gname, c])))
        for c in ("median_pbr", "median_roe", "n_members"))]
    if bad or set(a.index) != set(b.index):
        return Check("리포트", "그룹별 중앙값 재현", "실패", f"CSV와 다름: {bad or sorted(set(a.index) ^ set(b.index))}")
    return Check("리포트", "그룹별 중앙값 재현", "통과", f"{len(a)}개 행이 CSV와 같음")


def _beta_source(c: CompanyAnalysis) -> str:
    b = c.rules.beta if c.rules else None
    if b is None:
        return "FinanceDataReader 종가 회귀"
    unit = {"W": "주간", "M": "월간"}[b.frequency]
    return f"FinanceDataReader {unit} 종가, {b.market_index_label}({b.market_index}) 회귀 {b.window_years}년"


def _beta_check(c: CompanyAnalysis) -> str:
    b = c.rules.beta if c.rules else None
    return "—" if b is None else f"{b.describe()} 미달이면 베타 {b.fallback:g}(config/valuation.yaml)"


def data_sources(a: Mapping[str, Any], company: CompanyAnalysis | None) -> tuple[dict[str, str], ...]:
    """데이터 출처 표(상태 열에 실제 연결 여부)."""
    coe = a["cost_of_equity"]
    rf, erp, g = coe["risk_free"], coe["equity_risk_premium"], a["g"]
    rows = [
        {"item": "주가·시가총액", "source": "FinanceDataReader(네이버 일별 시세) 종가 × 정기보고서 유통주식수",
         "basis": f"기준일 {a['as_of']} 종가", "check": "기준일 이전 마지막 거래일, 지연 일수 점검", "status": CONNECTED},
        {"item": "재무제표", "source": "DART OpenAPI 단일회사 전체 재무제표, 연결 우선·지배주주",
         "basis": f"{a['basis_period']}, 접수번호·공시일 기록",
         "check": "대차·지배+비지배 항등식 자동 점검. 공시 원문 숫자 대조는 별도 대조표", "status": CONNECTED},
        {"item": "업종 대상·분류", "source": "DART 업종코드 + 사업보고서 '주요 제품' 절",
         "basis": f"결정일 {a.get('universe_decided_at', '')}", "check": "분류 근거 인용문을 공시 원문과 자동 대조",
         "status": CONNECTED},
        {"item": "무위험금리", "source": str(rf["source_name"]), "basis": f"{rf['as_of']} · {rf['value']:.3%}",
         "check": "ECOS 자동 연결은 계획", "status": MANUAL},
        {"item": "주식위험프리미엄", "source": str(erp["source_name"]), "basis": f"{erp['as_of']} · {erp['value']:.1%}",
         "check": "—", "status": MANUAL},
        {"item": "장기성장률 g", "source": str(g["source_name"]), "basis": f"{g['as_of']} · {g['value']:.0%}",
         "check": "r × g 판정 분포 표로 민감도 확인", "status": MANUAL},
    ]
    if company is not None:
        rows += [
            {"item": f"이자부부채·이자비용({company.name})", "source": "사업보고서 연결감사보고서 주석",
             "basis": f"FY{company.fiscal_year} 말·전기말", "check": "인용문·금액을 공시 원문과 자동 대조",
             "status": "수기 입력(원문 대조)"},
            {"item": f"베타({company.name})", "source": _beta_source(company),
             "basis": company.provenance["beta"], "check": _beta_check(company), "status": CONNECTED},
        ]
    rows += [
        {"item": "일회성 손익", "source": "DART 주석, 분류 후 사람 검수", "basis": "—",
         "check": "—", "status": "미구현"},
        {"item": "컨센서스", "source": "사용자 입력(data/private)", "basis": "—",
         "check": "공개 리포트에 넣지 않음", "status": "미사용"},
    ]
    return tuple(rows)


def build_live_context(
    out: ScreeningOutput,
    *,
    universe: Universe | None = None,
    company: CompanyAnalysis | None = None,
    report_config: Mapping[str, Any] | None = None,
) -> LiveReportContext:
    """산출물과 기업 분석 결과로 리포트 데이터를 만든다.

    Args:
        report_config: 표시 설정(r × g 표 격자, PBR 축 상한). None이면 ``config/report.yaml``.
    """
    rc = report_config if report_config is not None else load_report_config()
    grid = rc.get("verdict_grid") or {}
    grid_r_cfg = tuple(float(x) for x in grid.get("r_values", ()))
    grid_g = tuple(float(x) for x in grid.get("g_values", ()))
    if not grid_r_cfg or not grid_g:
        raise ValueError("report 설정에 verdict_grid.r_values·g_values가 필요함")
    a = out.assumptions
    r, g = float(a["cost_of_equity"]["r"]), float(a["g"]["value"])
    uni = universe or load_universe(a["universe"])
    res = reclassify(out)
    extra = [c for c in EXTRA_COLUMNS if c in out.table.columns]
    merged = res.table.merge(out.table[["ticker", *extra]], on="ticker", how="left")
    for c in ("universe_flags", "group"):
        merged[c] = merged[c].fillna("")
    res = ScreeningResult(merged, res.peer_groups, res.r, res.g, res.config, res.sources)
    gm = group_medians(merged)

    valid = merged[merged["roe"].notna() & merged["pbr"].notna()]
    b1, b0 = np.polyfit(valid["roe"], valid["pbr"], 1)

    grid_r = sorted({*grid_r_cfg, round(r, 6)})
    checks = [_verdict_check(out, res), _medians_check(out.group_medians, gm), *out.checks]
    if company is not None:
        checks += list(company.checks)

    excluded = tuple({"ticker": e.ticker, "name": e.name, "reason": e.reason} for e in uni.excluded)
    cls = uni.classification if uni.classification is not None else pd.DataFrame()
    return LiveReportContext(
        title=f"{a['sector']} 업종 스크리닝 · 기준일 {a['as_of']}",
        as_of=str(a["as_of"]), basis_period=str(a["basis_period"]), sector=str(a["sector"]),
        screening_dir=out.directory, assumptions=a, r=r, g=g, screening=res, headline_screen=headline(res),
        regression=(float(b0), float(b1)), group_medians=gm, excluded=excluded, classification=cls,
        verdict_grid=verdict_grid(out, grid_r, grid_g), company=company,
        data_sources=data_sources(a, company), checks=tuple(checks),
        breakeven=breakeven_r(out), groups=tuple(uni.groups), min_share=uni.min_cosmetics_share, revenue_scope=uni.revenue_scope,
        pbr_axis_cap=float((rc.get("display") or {}).get("pbr_axis_cap", 10.0)),
    )
