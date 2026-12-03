"""스크리닝 대상 목록(업종 유니버스) 정의와 점검 (비교 대상 직접 지정).

대상은 ``config/universe/{key}.yaml``에 종목별로 적는다. 선정 규칙(업종코드)을 함께 적어 두고
DART 업종코드 스캔 결과와 대조해 규칙에 맞는데 빠진 종목·규칙 밖인데 근거 없이 들어간 종목을 보인다.

사업 모델 구분과 화장품 관련 매출 비중은 분류 CSV(yaml의 ``classification``)가 정한다.
- group: 사업보고서 "주요 제품" 절에서 매출 비중이 가장 큰 사업.
- cosmetics_share가 min_cosmetics_share 미만이면 대상에서 빼서 제외 목록으로 옮긴다.
  단, exceptions(LG생활건강·애경산업)는 유지하고 "예외 포함" 플래그를 붙인다.
- status가 "수기 확인 필요"인 회사는 숨기지 않고 대상에 두되 플래그를 붙인다(판단은 수기 확인).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from screener.validation import Check

UNIVERSE_DIR = Path(__file__).resolve().parents[3] / "config" / "universe"

FLAG_EXCEPTION = "예외 포함"
FLAG_MANUAL = "수기 확인 필요"
STATUS_CONFIRMED = "확인"
GROUP_UNCLASSIFIED = "미분류"  # 수기 확인 필요 회사: 전체 판정에는 넣고 그룹 중앙값에서는 뺀다
STATUSES = (STATUS_CONFIRMED, FLAG_MANUAL)
CLASSIFICATION_COLUMNS = (
    "ticker", "name", "rcept_no", "group", "largest_business", "largest_business_share",
    "cosmetics_share", "cosmetics_share_basis", "evidence", "status", "note",
)


@dataclass(frozen=True)
class Member:
    """대상 종목.

    Attributes:
        ticker: 보통주 종목코드(6자리).
        name: 종목명.
        corp_code: DART 고유번호.
        induty_code: 선정 시점의 DART 업종코드.
        group: 사업 모델 구분(분류 CSV가 있으면 그 값).
        preferred_tickers: 시가총액에 더할 우선주 종목코드.
        note: 선정 근거.
        cosmetics_share: 화장품 관련 매출 비중(소수). 모르면 None.
        flags: 출력에 표시할 표지(예외 포함, 수기 확인 필요).
    """

    ticker: str
    name: str
    corp_code: str
    induty_code: str
    group: str
    preferred_tickers: tuple[str, ...] = ()
    note: str = ""
    cosmetics_share: float | None = None
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Excluded:
    """규칙에는 맞지만 제외한 종목과 이유."""

    ticker: str
    name: str
    reason: str


@dataclass(frozen=True)
class Universe:
    """업종 유니버스.

    Attributes:
        key: 파일 이름(예: ``cosmetics``).
        label: 업종 이름(스크리닝 sector 값).
        rule: 선정 규칙 설명.
        induty_codes: 규칙의 업종코드.
        markets: 대상 시장 구분(corp_cls; Y 유가증권, K 코스닥).
        groups: 허용하는 사업 모델 구분 값.
        members: 대상 종목(비중 규칙으로 뺀 회사는 제외).
        excluded: 제외 종목(지주회사, 비중 미달 등).
        decided_at: 목록 확정일.
        exceptions: 비중 규칙의 예외 종목코드.
        min_cosmetics_share: 업종 관련 매출 비중 하한(화장품 업종은 화장품 관련 매출).
        revenue_scope: 업종 관련 매출로 세는 범위(include·exclude·mixed 설명). 분류 CSV 작성 기준.
        classification: 분류 CSV 원본(없으면 None).
    """

    key: str
    label: str
    rule: str
    induty_codes: tuple[str, ...]
    markets: tuple[str, ...]
    groups: tuple[str, ...]
    members: tuple[Member, ...]
    excluded: tuple[Excluded, ...]
    decided_at: str
    exceptions: tuple[str, ...] = ()
    min_cosmetics_share: float | None = None
    revenue_scope: Mapping[str, Any] | None = field(default=None, compare=False)
    classification: pd.DataFrame | None = field(default=None, compare=False)

    def frame(self) -> pd.DataFrame:
        """대상 종목 표."""
        rows = []
        for m in self.members:
            d = dict(m.__dict__)
            d["flags"] = "; ".join(m.flags)
            rows.append(d)
        return pd.DataFrame(rows)


def _share(v: object) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "":
        return None
    return float(v)


def load_classification(path: Path) -> pd.DataFrame:
    """분류 CSV를 읽는다(종목코드는 문자열 6자리).

    Raises:
        ValueError: 열 누락, status 값 오류, 비중이 0~1 밖일 때, 미분류인데 수기 확인 표시가 없을 때.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in CLASSIFICATION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: 열 누락 {missing}")
    df["ticker"] = df["ticker"].str.zfill(6)
    bad = df.loc[~df["status"].isin(STATUSES), "ticker"].tolist()
    if bad:
        raise ValueError(f"{path.name}: status는 {STATUSES} 중 하나여야 함: {bad}")
    for col in ("cosmetics_share", "largest_business_share"):
        vals = [(t, _share(v)) for t, v in zip(df["ticker"], df[col])]
        out = [t for t, v in vals if v is not None and not 0 <= v <= 1]
        if out:
            raise ValueError(f"{path.name}: {col}은 소수(0~1): {out}")
    loose = df.loc[(df["group"] == GROUP_UNCLASSIFIED) & (df["status"] != FLAG_MANUAL), "ticker"].tolist()
    if loose:
        raise ValueError(f"{path.name}: group {GROUP_UNCLASSIFIED}는 status {FLAG_MANUAL}와 함께 써야 함: {loose}")
    return df


def load_universe(key_or_path: str | Path) -> Universe:
    """유니버스 파일(과 분류 CSV)을 읽고 검증한다.

    Args:
        key_or_path: ``"cosmetics"`` 같은 이름(``config/universe/`` 아래) 또는 파일 경로.

    Raises:
        ValueError: 종목코드 중복, 허용되지 않은 group, 대상·제외 목록 중복, 분류 CSV에 없는 대상 종목.
    """
    path = Path(key_or_path)
    if path.suffix not in (".yaml", ".yml"):
        path = UNIVERSE_DIR / f"{key_or_path}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    groups = tuple(raw.get("groups") or ())
    exceptions = tuple(str(t).zfill(6) for t in raw.get("exceptions") or ())
    min_share = raw.get("min_cosmetics_share")
    min_share = None if min_share is None else float(min_share)

    cls = None
    if raw.get("classification"):
        cls = load_classification(path.parent / str(raw["classification"]))
    cls_by = cls.set_index("ticker") if cls is not None else None

    members: list[Member] = []
    excluded = [
        Excluded(ticker=str(e["ticker"]).zfill(6), name=str(e["name"]), reason=str(e["reason"]))
        for e in raw.get("excluded") or ()
    ]
    for m in raw.get("members") or ():
        ticker = str(m["ticker"]).zfill(6)
        base = dict(
            ticker=ticker, name=str(m["name"]), corp_code=str(m["corp_code"]).zfill(8),
            induty_code=str(m["induty_code"]),
            preferred_tickers=tuple(str(p).zfill(6) for p in (m.get("preferred_tickers") or ())),
            note=str(m.get("note", "")),
        )
        if cls_by is None:
            members.append(Member(group=str(m["group"]), **base))
            continue
        if ticker not in cls_by.index:
            raise ValueError(f"분류 CSV에 없는 대상 종목: {m['name']}({ticker})")
        c = cls_by.loc[ticker]
        share = _share(c["cosmetics_share"])
        flags: list[str] = []
        if c["status"] == FLAG_MANUAL:
            flags.append(FLAG_MANUAL)
        below = min_share is not None and share is not None and share < min_share
        if below and ticker not in exceptions:
            excluded.append(Excluded(ticker, base["name"],
                                     f"{raw['label']} 관련 매출 비중 {share:.1%} < {min_share:.0%}: {c['cosmetics_share_basis']}"))
            continue
        if ticker in exceptions:
            flags.append(FLAG_EXCEPTION)
        members.append(Member(group=str(c["group"]), cosmetics_share=share, flags=tuple(flags), **base))

    tickers = [m.ticker for m in members]
    dup = sorted({t for t in tickers if tickers.count(t) > 1})
    if dup:
        raise ValueError(f"대상 종목코드 중복: {dup}")
    bad = [f"{m.name}:{m.group}" for m in members if groups and m.group not in groups]
    if bad:
        raise ValueError(f"허용되지 않은 group 값 {bad} (허용: {list(groups)})")
    both = sorted(set(tickers) & {e.ticker for e in excluded})
    if both:
        raise ValueError(f"대상과 제외 목록에 모두 있는 종목: {both}")
    return Universe(
        key=path.stem,
        label=str(raw["label"]),
        rule=str(raw.get("rule", "")),
        induty_codes=tuple(str(c) for c in raw.get("induty_codes") or ()),
        markets=tuple(str(c) for c in raw.get("markets") or ("Y", "K")),
        groups=groups,
        members=tuple(members),
        excluded=tuple(excluded),
        decided_at=str(raw.get("decided_at", "")),
        exceptions=exceptions,
        min_cosmetics_share=min_share,
        revenue_scope=raw.get("revenue_scope"),
        classification=cls,
    )


def check_universe(universe: Universe, scan: pd.DataFrame) -> list[Check]:
    """업종코드 스캔 결과와 대상 목록을 대조한다.

    Args:
        universe: 대상 목록.
        scan: 기업개황 표(열 stock_code, corp_name, corp_cls, induty_code).

    Returns:
        - 규칙(업종코드·시장)에 맞는데 대상·제외 어디에도 없는 종목 → 경고
        - 대상인데 현재 업종코드가 규칙과 다르고 note에 근거도 없는 종목 → 경고
        - 대상인데 스캔에 없는 종목(상장폐지 등) → 실패
    """
    out: list[Check] = []
    s = scan.assign(stock_code=scan["stock_code"].astype(str).str.zfill(6), induty_code=scan["induty_code"].astype(str))
    rule_hit = s[s["induty_code"].isin(universe.induty_codes) & s["corp_cls"].isin(universe.markets)]
    known = {m.ticker for m in universe.members} | {e.ticker for e in universe.excluded}
    unlisted = rule_hit[~rule_hit["stock_code"].isin(known)]
    if len(unlisted):
        names = ", ".join(f"{r.corp_name}({r.stock_code})" for r in unlisted.itertuples())
        out.append(Check("대상", "규칙에 맞는데 목록에 없는 종목", "경고", f"{len(unlisted)}개사: {names}"))
    else:
        out.append(Check("대상", "규칙에 맞는데 목록에 없는 종목", "통과", f"업종코드 {list(universe.induty_codes)} 모두 반영"))

    by_code = s.set_index("stock_code")
    off_rule, gone = [], []
    for m in universe.members:
        if m.ticker not in by_code.index:
            gone.append(f"{m.name}({m.ticker})")
            continue
        code = str(by_code.at[m.ticker, "induty_code"])
        if code not in universe.induty_codes and not m.note:
            off_rule.append(f"{m.name}:{code}")
    out.append(
        Check("대상", "규칙 밖 종목의 근거", "경고", f"근거 없는 규칙 밖 종목: {off_rule}")
        if off_rule else Check("대상", "규칙 밖 종목의 근거", "통과", "규칙 밖 종목은 모두 note에 근거 있음")
    )
    out.append(
        Check("대상", "스캔에 없는 대상 종목", "실패", f"상장 목록에 없음: {gone}")
        if gone else Check("대상", "스캔에 없는 대상 종목", "통과", f"{len(universe.members)}개사 모두 상장 목록에 있음")
    )
    return out


def check_classification(universe: Universe, section_texts: Mapping[str, str | None]) -> list[Check]:
    """분류 CSV의 근거 인용문이 공시 원문에 있는지, 비중 규칙이 맞게 적용됐는지 점검한다.

    Args:
        universe: 분류 CSV를 가진 유니버스.
        section_texts: 접수번호 → '주요 제품' 절 텍스트(못 뽑았으면 None).

    Returns:
        회사별 근거 대조(인용문이 원문에 없으면 실패), 수기 확인 필요 목록(경고), 예외 포함 목록(경고).
    """
    from screener.data.dart.documents import evidence_found  # 순환 import 방지

    cls = universe.classification
    if cls is None:
        return [Check("분류", "분류 CSV", "경고", "분류 CSV 없음: 사업 모델 구분 근거 미기록")]
    out: list[Check] = []
    for r in cls.itertuples():
        label = f"근거 대조 {r.name}({r.ticker})"
        text = section_texts.get(r.rcept_no)
        if text is None:
            status = "경고" if r.status == FLAG_MANUAL else "실패"
            out.append(Check("분류", label, status, f"원문 '주요 제품' 절을 읽지 못함(접수번호 {r.rcept_no})"))
            continue
        if not r.evidence.strip():
            out.append(Check("분류", label, "경고" if r.status == FLAG_MANUAL else "실패", "근거 인용문 없음"))
            continue
        miss = evidence_found(r.evidence, text)
        out.append(
            Check("분류", label, "실패", f"원문에 없는 인용문: {miss}")
            if miss else Check("분류", label, "통과", f"인용문 {len(r.evidence.split('‖'))}개 원문 일치")
        )
    manual = [m for m in universe.members if FLAG_MANUAL in m.flags]
    unclassified = [m.name for m in manual if m.group == GROUP_UNCLASSIFIED]
    pending = [m.name for m in manual if m.group != GROUP_UNCLASSIFIED]
    parts = []
    if unclassified:
        parts.append(f"{GROUP_UNCLASSIFIED} {len(unclassified)}개사: {', '.join(unclassified)} "
                     "(전체 판정에 포함, 그룹 중앙값에서 제외)")
    if pending:
        parts.append(f"판단 대기 {len(pending)}개사: {', '.join(pending)} (수기 확인 필요)")
    out.append(Check("분류", "수기 확인 필요", "경고" if manual else "통과", "; ".join(parts) if manual else "없음"))
    exc = [f"{m.name} {m.cosmetics_share:.1%}" if m.cosmetics_share is not None else m.name
           for m in universe.members if FLAG_EXCEPTION in m.flags]
    if exc:
        below = (f"{universe.label} 관련 매출 비중 {universe.min_cosmetics_share:.0%} 미만"
                 if universe.min_cosmetics_share is not None else "비중 규칙 예외")
        out.append(Check("분류", FLAG_EXCEPTION, "경고", f"{below}이나 대상 유지: {', '.join(exc)}"))
    return out


def rule_candidates(scan: pd.DataFrame, induty_codes: Sequence[str], markets: Sequence[str] = ("Y", "K")) -> pd.DataFrame:
    """업종코드 규칙에 맞는 상장사(목록 작성용)."""
    s = scan.assign(induty_code=scan["induty_code"].astype(str))
    return s[s["induty_code"].isin(list(induty_codes)) & s["corp_cls"].isin(list(markets))].reset_index(drop=True)
