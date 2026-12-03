"""스크리닝 판정.

흐름:
1. 종목마다 비교집단을 정한다. 사용자 지정 비교집단 → 업종 → 상위 업종 → 전체 순.
   업종(또는 상위 업종) 표본이 ``min_peers`` 미만이면 다음 단계로 대체하고 그 사실을 기록한다.
2. 비교집단의 PBR·ROE 분위수(25/50/75)를 구한다. 결측·PBR ≤ 0·사용자 제외 종목은
   통계에서 빼고 이유와 함께 기록한다.
3. ROE ≤ 0(적자)이면 정당 PBR이 0 이하라 비교할 수 없으므로 "판정 불가(적자)"로 따로 분류한다.
4. 나머지 중 비교집단 중앙 PBR 미만인 종목만 판정한다.
   일회성 플래그 → 제외. 정당 PBR ≤ 0 또는 실제/정당 ≥ justified_ratio → 제외("할인 정당").
   실제/정당 < candidate_ratio → 후보. 그 사이 → 관찰.

비율은 소수(0.10 = 10%)로 받는다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import pandas as pd
import yaml

from screener.valuation.multiples import justified_pbr

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "screening.yaml"

VERDICT_CANDIDATE = "후보"
VERDICT_WATCH = "관찰"
VERDICT_EXCLUDED = "제외"
VERDICT_ABOVE_MEDIAN = "중앙값 이상"
VERDICT_NOT_EVALUATED = "판정 불가"
VERDICT_LOSS = "판정 불가(적자)"

REQUIRED_COLUMNS = ("ticker", "name", "sector", "roe", "pbr")


@dataclass(frozen=True)
class ScreeningConfig:
    """판정 임계값.

    Attributes:
        candidate_ratio: 실제/정당 PBR이 이 값 미만이면 후보.
        justified_ratio: 실제/정당 PBR이 이 값 이상이면 제외(할인 정당).
        min_peers: 비교집단 최소 표본 수.
        beta: 스크리닝 자기자본비용 r = rf + beta × ERP의 업종 공통 베타.
    """

    candidate_ratio: float = 0.6
    justified_ratio: float = 0.8
    min_peers: int = 15
    beta: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.candidate_ratio < self.justified_ratio:
            raise ValueError(
                f"0 < candidate_ratio < justified_ratio 이어야 함: "
                f"{self.candidate_ratio}, {self.justified_ratio}"
            )
        if self.min_peers < 1:
            raise ValueError(f"min_peers ≥ 1 이어야 함: {self.min_peers}")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> ScreeningConfig:
    """YAML 설정 파일에서 임계값을 읽는다. 파일에 없는 키는 기본값."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    unknown = set(data) - {"candidate_ratio", "justified_ratio", "min_peers", "beta"}
    if unknown:
        raise ValueError(f"알 수 없는 설정 키: {sorted(unknown)}")
    return ScreeningConfig(**data)


@dataclass(frozen=True)
class PeerGroupSummary:
    """비교집단 요약(근거를 숨기지 않는다).

    Attributes:
        key: 비교집단 식별자. 예: "업종:화학", "상위 업종:소재", "전체", "사용자 지정:005930".
        level: "custom" / "sector" / "parent_sector" / "all".
        n: 통계에 쓴 표본 수.
        tickers: 통계에 쓴 종목.
        pbr_quantiles: PBR 25/50/75 분위수.
        roe_quantiles: ROE 25/50/75 분위수.
        excluded: 비교집단 후보였으나 통계에서 뺀 종목과 이유.
        fallback_paths: 표본 부족으로 이 집단으로 대체된 업종 → 시도한 비교집단과 표본 수.
            예: {"화학": ("업종:화학(n=8)", "상위 업종:소재(n=20)")}.
    """

    key: str
    level: str
    n: int
    tickers: tuple[str, ...]
    pbr_quantiles: Mapping[str, float]
    roe_quantiles: Mapping[str, float]
    excluded: Mapping[str, str]
    fallback_paths: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def fallback_used(self) -> bool:
        """대체 규칙으로 이 집단을 쓴 업종이 있는지."""
        return bool(self.fallback_paths)


@dataclass(frozen=True)
class ScreeningResult:
    """판정 결과와 판정에 쓴 가정 전부.

    Attributes:
        table: 종목별 판정 표.
        peer_groups: 비교집단 키 → 요약.
        r: 자기자본비용.
        g: 장기 성장률.
        config: 임계값.
        sources: r, g의 출처.
    """

    table: pd.DataFrame
    peer_groups: Mapping[str, PeerGroupSummary]
    r: float
    g: float
    config: ScreeningConfig
    sources: Mapping[str, str]

    def counts(self) -> dict[str, int]:
        """판정별 종목 수."""
        return self.table["verdict"].value_counts().to_dict()

    def assumptions(self) -> dict[str, object]:
        """리포트에 표시할 가정."""
        return {"r": self.r, "g": self.g, **asdict(self.config), "sources": dict(self.sources)}


def _quantiles(s: pd.Series) -> dict[str, float]:
    if s.empty:
        return {"q25": math.nan, "q50": math.nan, "q75": math.nan}
    q = s.quantile([0.25, 0.5, 0.75])
    return {"q25": float(q.loc[0.25]), "q50": float(q.loc[0.5]), "q75": float(q.loc[0.75])}


def _exclusion_reason(row: pd.Series) -> str | None:
    """비교집단 통계에서 뺄 이유. 없으면 None."""
    user = row.get("exclude")
    if isinstance(user, str) and user:
        return f"사용자 제외: {user}"
    for col in ("roe", "pbr"):
        v = row[col]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return f"결측: {col}"
    if row["pbr"] <= 0:
        return "PBR ≤ 0(자본잠식)"
    return None


def _flag(row: pd.Series) -> str:
    v = row.get("flags", "")
    return v if isinstance(v, str) else ""


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def classify(
    df: pd.DataFrame,
    r: float,
    g: float,
    config: ScreeningConfig | None = None,
    *,
    sector_parent: Mapping[str, str] | None = None,
    custom_peers: Mapping[str, Sequence[str]] | None = None,
    sources: Mapping[str, str] | None = None,
) -> ScreeningResult:
    """업종 상대 저PBR 종목을 정당 PBR과 비교해 후보·관찰·제외로 판정한다.

    Args:
        df: 종목 표. 필수 열 ticker, name, sector, roe, pbr.
            선택 열 per, flags(일회성 등 경고 문구, 없으면 ""), exclude(사용자 제외 이유).
        r: 자기자본비용(소수).
        g: 장기 성장률(소수).
        config: 임계값. None이면 기본값(설정 파일은 load_config로 읽어 넘긴다).
        sector_parent: 업종 → 상위 업종. 업종 표본 부족 시 대체에 쓴다.
        custom_peers: 종목 → 비교 대상 종목 목록. 지정한 종목은 업종 대신 이 집단과 비교.
            목록에 대상 종목 자신이 없어도 통계에 함께 넣는다.
        sources: r, g의 출처. 기본 "user".

    Returns:
        ScreeningResult. table 열: ticker, name, sector, roe, pbr, per, flags,
        peer_group, peer_median_pbr, peer_median_roe, below_median, justified_pbr, ratio,
        verdict, reason.

    Raises:
        ValueError: 필수 열 누락, ticker 중복, g ≥ r, 사용자 지정 비교 대상에 없는 종목.
    """
    config = config or ScreeningConfig()
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"필수 열 누락: {missing_cols}")
    if df["ticker"].duplicated().any():
        raise ValueError(f"ticker 중복: {df.loc[df['ticker'].duplicated(), 'ticker'].tolist()}")
    if g >= r:
        raise ValueError(f"g ≥ r: r={r}, g={g}")
    src = {"r": "user", "g": "user", **(sources or {})}

    data = df.copy().reset_index(drop=True)
    for col, default in (("per", math.nan), ("flags", ""), ("exclude", "")):
        if col not in data.columns:
            data[col] = default
    data = data.set_index("ticker", drop=False)
    sector_parent = dict(sector_parent or {})
    known = set(data.index)

    excl = {t: _exclusion_reason(data.loc[t]) for t in data.index}

    def summarize(key: str, level: str, members: Sequence[str]) -> PeerGroupSummary:
        valid = [t for t in members if excl[t] is None]
        sub = data.loc[valid]
        return PeerGroupSummary(
            key=key,
            level=level,
            n=len(valid),
            tickers=tuple(valid),
            pbr_quantiles=_quantiles(sub["pbr"].astype(float)),
            roe_quantiles=_quantiles(sub["roe"].astype(float)),
            excluded={t: excl[t] for t in members if excl[t] is not None},
        )

    def n_valid(members: Sequence[str]) -> int:
        return sum(excl[t] is None for t in members)

    groups: dict[str, PeerGroupSummary] = {}
    fallback_paths: dict[str, dict[str, tuple[str, ...]]] = {}
    sector_group_key: dict[str, str] = {}

    # 업종별 비교집단 결정 (업종 → 상위 업종 → 전체)
    for sector in data["sector"].unique():
        members = data.index[data["sector"] == sector].tolist()
        path = [f"업종:{sector}(n={n_valid(members)})"]
        if n_valid(members) >= config.min_peers:
            key, level, chosen = f"업종:{sector}", "sector", members
        else:
            parent = sector_parent.get(sector)
            chosen = None
            if parent is not None:
                p_members = [
                    t for t in data.index
                    if data.at[t, "sector"] == parent or sector_parent.get(data.at[t, "sector"]) == parent
                ]
                path.append(f"상위 업종:{parent}(n={n_valid(p_members)})")
                if n_valid(p_members) >= config.min_peers:
                    key, level, chosen = f"상위 업종:{parent}", "parent_sector", p_members
            if chosen is None:
                key, level, chosen = "전체", "all", data.index.tolist()
                path.append(f"전체(n={n_valid(chosen)})")
            fallback_paths.setdefault(key, {})[sector] = tuple(path)
        if key not in groups:
            groups[key] = summarize(key, level, chosen)
        sector_group_key[sector] = key
    for key, paths in fallback_paths.items():
        groups[key] = replace(groups[key], fallback_paths=paths)

    # 사용자 지정 비교집단
    ticker_group_key: dict[str, str] = {}
    for t, peers in (custom_peers or {}).items():
        if t not in known:
            raise ValueError(f"custom_peers 대상 종목이 표에 없음: {t}")
        unknown = [p for p in peers if p not in known]
        if unknown:
            raise ValueError(f"custom_peers[{t}]에 표에 없는 종목: {unknown}")
        members = list(dict.fromkeys([t, *peers]))
        key = f"사용자 지정:{t}"
        groups[key] = summarize(key, "custom", members)
        ticker_group_key[t] = key

    rows = []
    for t in data.index:
        row = data.loc[t]
        key = ticker_group_key.get(t, sector_group_key[row["sector"]])
        grp = groups[key]
        med_pbr = grp.pbr_quantiles["q50"]
        med_roe = grp.roe_quantiles["q50"]
        out = {
            "ticker": t,
            "name": row["name"],
            "sector": row["sector"],
            "roe": row["roe"],
            "pbr": row["pbr"],
            "per": row["per"],
            "flags": _flag(row),
            "peer_group": key,
            "peer_median_pbr": med_pbr,
            "peer_median_roe": med_roe,
            "below_median": bool(row["pbr"] < med_pbr) if excl[t] is None else False,
            "justified_pbr": math.nan,
            "ratio": math.nan,
        }
        if excl[t] is not None:
            out.update(verdict=VERDICT_NOT_EVALUATED, reason=excl[t])
            rows.append(out)
            continue

        roe, pbr = float(row["roe"]), float(row["pbr"])
        if roe <= 0:
            out.update(verdict=VERDICT_LOSS,
                       reason=f"ROE {_pct(roe)} ≤ 0: 정당 PBR이 0 이하라 비교할 수 없음")
            rows.append(out)
            continue
        jp = justified_pbr(roe, r, g).value
        ratio = pbr / jp if jp > 0 else math.inf
        out.update(justified_pbr=jp, ratio=ratio)

        if math.isnan(med_pbr) or pbr >= med_pbr:
            verdict, reason = VERDICT_ABOVE_MEDIAN, f"PBR이 비교집단 중앙값({med_pbr:.2f}배) 이상"
        elif out["flags"]:
            verdict, reason = VERDICT_EXCLUDED, out["flags"]
        elif jp <= 0 or ratio >= config.justified_ratio:
            verdict = VERDICT_EXCLUDED
            reason = (
                f"ROE {_pct(roe)}가 자본비용 {_pct(r)}보다 낮아 할인이 정당"
                if roe < r
                else "정당 PBR과 차이가 작음"
            )
        elif ratio < config.candidate_ratio:
            verdict = VERDICT_CANDIDATE
            reason = f"ROE {_pct(roe)}에 비해 PBR이 정당 수준의 {round(ratio * 100)}%"
        else:
            verdict, reason = VERDICT_WATCH, "할인 폭이 애매해 관찰"
        out.update(verdict=verdict, reason=reason)
        rows.append(out)

    table = pd.DataFrame(rows)
    return ScreeningResult(table, groups, r, g, config, src)


def headline(result: ScreeningResult) -> str:
    """결론 문장.

    예: "저PBR 12개사 중 3개사만 수익성에 비해 싸다. 8개사는 할인에 이유가 있고 1개사는 적자로 판정하지 않았다".
    후보가 0개면 첫 문장은 "저PBR N개사 중 수익성에 비해 싼 기업은 없다."
    저PBR 수에는 비교집단 중앙 PBR 미만인 적자 기업도 들어간다.
    """
    t = result.table
    c = result.counts()
    loss_low = int(((t["verdict"] == VERDICT_LOSS) & t["below_median"]).sum())
    low = sum(c.get(k, 0) for k in (VERDICT_CANDIDATE, VERDICT_WATCH, VERDICT_EXCLUDED)) + loss_low
    n_cand = c.get(VERDICT_CANDIDATE, 0)
    first = (f"저PBR {low}개사 중 {n_cand}개사만 수익성에 비해 싸다. " if n_cand
             else f"저PBR {low}개사 중 수익성에 비해 싼 기업은 없다. ")
    text = first + f"{c.get(VERDICT_EXCLUDED, 0)}개사는 할인에 이유가 있"
    return text + (f"고 {loss_low}개사는 적자로 판정하지 않았다" if loss_low else "다")
