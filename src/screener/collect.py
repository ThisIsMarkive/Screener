"""수집·스크리닝 배치 실행.

사용 예::

    # 1) 상장사 업종코드 스캔(약 4,000건, 캐시되므로 중단 후 다시 실행하면 이어서 받음)
    python -m screener.collect scan-industry

    # 2) 화장품 업종 스크리닝: FY2025 재무, 2026-12-02 종가, r = rf + ERP(베타 1)
    python -m screener.collect screen --universe cosmetics --fy 2025 --as-of 2026-12-02 \\
        --rf 0.03 --rf-source "한국은행 ECOS 국고채 10년(수기)" --rf-date 2026-12-01 \\
        --erp 0.06 --erp-source "사용자 가정" --erp-date 2026-12-02 --g 0.02

출력:
    data/cache/snapshots/{as_of}/{universe}_fy{FY}_snapshot.csv, _financials.csv   (수집 스냅샷)
    output/screening/{universe}_{as_of}/screening.csv, group_medians.csv, checks.csv, assumptions.yaml
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from screener.data.dart.client import DartClient
from screener.data.dart.corp import listed_corps, scan_industry_codes
from screener.data.prices.fdr import PricePoint, manual_price
from screener.data.dart.documents import product_section
from screener.pipeline.sector_snapshot import (
    Assumption,
    CostOfEquity,
    build_snapshot,
    run_screening,
    verdict_shift,
)
from screener.screening.classify import headline, load_config
from screener.screening.universe import check_classification, check_universe, load_universe
from screener.validation import Check, summarize

DEFAULT_SCAN_PATH = Path("data/cache/dart/industry_scan.csv")
EOK = 1e8


def _pct(x: Any, digits: int = 1) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{digits}f}%"


def _x(x: Any) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}배"


def _eok(x: Any) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x / EOK:,.0f}억 원"


def load_price_csv(path: Path, as_of: date) -> dict[str, PricePoint]:
    """수기 종가 CSV(열 ticker, close, trade_date) → 종목코드별 PricePoint(source="user")."""
    df = pd.read_csv(path, dtype={"ticker": str})
    return {
        str(r.ticker).zfill(6): manual_price(str(r.ticker).zfill(6), float(r.close), date.fromisoformat(str(r.trade_date)), as_of)
        for r in df.itertuples()
    }


def cmd_scan_industry(args: argparse.Namespace) -> int:
    client = DartClient(min_interval=args.min_interval)
    corps = listed_corps(client)
    print(f"상장사 {len(corps)}곳 기업개황 조회(캐시 우선)")
    scan = scan_industry_codes(
        client, corps["corp_code"],
        progress=lambda i, n: print(f"  {i}/{n}", flush=True) if i % 250 == 0 or i == n else None,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scan.to_csv(args.out, index=False)
    print(f"저장: {args.out} ({len(scan)}곳, 네트워크 {client.network_calls}건, 캐시 {client.cache_hits}건)")
    return 0


def cmd_screen(args: argparse.Namespace) -> int:
    as_of = date.fromisoformat(args.as_of)
    universe = load_universe(args.universe)
    coe = CostOfEquity(
        risk_free=Assumption(args.rf, args.rf_source, args.rf_date, provisional=args.rf_provisional),
        equity_risk_premium=Assumption(args.erp, args.erp_source, args.erp_date),
        beta=load_config().beta,
    )
    g = Assumption(args.g, args.g_source, args.g_date or args.as_of)
    manual = load_price_csv(args.price_csv, as_of) if args.price_csv else None
    client = DartClient()

    print(f"[{universe.label}] {len(universe.members)}개사 수집: FY{args.fy} 사업보고서, 주가 기준일 {as_of}")
    snap = build_snapshot(
        universe, args.fy, as_of, client, manual_prices=manual,
        progress=lambda s: print(f"  {s}", flush=True),
    )
    checks: list[Check] = []
    if args.industry_scan and Path(args.industry_scan).exists():
        checks += check_universe(universe, pd.read_csv(args.industry_scan, dtype=str))
    else:
        checks.append(Check("대상", "업종코드 스캔 대조", "경고", f"스캔 파일 없음({args.industry_scan}): scan-industry 먼저 실행"))
    checks += _classification_checks(universe, client, snap)
    gap = coe.risk_free.gap_days(as_of)
    checks.append(Check(
        "기간", "무위험금리 기준일과 주가 기준일", "경고" if gap or coe.risk_free.provisional else "통과",
        f"무위험금리 {coe.risk_free.as_of}, 주가 {as_of} ({gap:+d}일)"
        + (" · 임시값: 주가 기준일 값으로 교체 필요" if coe.risk_free.provisional else ""),
    ))
    checks += snap.checks

    config = load_config()
    result, groups = run_screening(snap, coe, g, config)
    compare = None
    if args.compare_r is not None and args.compare_r >= 0:
        ref = CostOfEquity(Assumption(args.compare_r, "비교용 r(9%)", args.as_of), Assumption(0.0, "-", args.as_of), beta=0.0)
        ref_result, _ = run_screening(snap, ref, g, config)
        compare = verdict_shift(result, ref_result)

    snap_dir = Path("data/cache/snapshots") / as_of.isoformat()
    snap_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{universe.key}_fy{args.fy}"
    snap.table.to_csv(snap_dir / f"{stem}_snapshot.csv", index=False)
    snap.financials.to_csv(snap_dir / f"{stem}_financials.csv", index=False)

    out_dir = Path(args.out_dir) / f"{universe.key}_{as_of.isoformat()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = result.table.merge(
        snap.table[["ticker", "market_cap", "net_income_owner", "equity_owner_end", "consolidation",
                    "period_end", "filed_at", "price", "price_date", "price_source", "shares_report"]],
        on="ticker", how="left",
    )
    table.insert(0, "basis_period", snap.meta["basis_period"])
    table.to_csv(out_dir / "screening.csv", index=False)
    groups.to_csv(out_dir / "group_medians.csv", index=False)
    pd.DataFrame([asdict(c) for c in checks]).to_csv(out_dir / "checks.csv", index=False)
    peer = {k: {"n": v.n, "level": v.level, "pbr_quantiles": v.pbr_quantiles, "roe_quantiles": v.roe_quantiles,
                "excluded": dict(v.excluded), "fallback_paths": {s: list(p) for s, p in v.fallback_paths.items()}}
            for k, v in result.peer_groups.items()}
    assumptions = {
        **snap.meta,
        "cost_of_equity": coe.as_dict(),
        "g": asdict(g),
        "thresholds": result.assumptions(),
        "peer_groups": peer,
        "universe_decided_at": universe.decided_at,
        "excluded_from_universe": [asdict(e) for e in universe.excluded],
        "price_sources": sorted(snap.table.get("price_source", pd.Series(dtype=str)).dropna().unique().tolist()),
    }
    (out_dir / "assumptions.yaml").write_text(
        yaml.safe_dump(assumptions, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    if compare is not None:
        assumptions["compare_r"] = {
            "r": args.compare_r, "counts": {k: {v: int(n) for v, n in d.items()} for k, d in compare.attrs["counts"].to_dict().items()},
            "changed": compare.to_dict("records"),
        }
        (out_dir / "assumptions.yaml").write_text(
            yaml.safe_dump(assumptions, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
    _print_summary(universe.label, snap.meta, coe, g, result, groups, table, checks, as_of, compare)
    print(f"\n저장: {out_dir}/ (screening.csv, group_medians.csv, checks.csv, assumptions.yaml)")
    print(f"      {snap_dir}/{stem}_snapshot.csv, {stem}_financials.csv")
    return 0


def _classification_checks(universe, client, snap) -> list[Check]:
    """분류 CSV 근거를 공시 원문과 대조하고, 분류에 쓴 보고서가 재무 수집 보고서와 같은지 본다."""
    cls = universe.classification
    if cls is None:
        return check_classification(universe, {})
    texts: dict[str, str | None] = {}
    for rc in cls["rcept_no"].unique():
        sec = product_section(client, rc)
        texts[rc] = None if sec is None else sec.text
    out = check_classification(universe, texts)
    fin = snap.table.set_index("ticker")["rcept_no"] if "rcept_no" in snap.table else pd.Series(dtype=str)
    diff = [f"{r.name}: 분류 {r.rcept_no} ≠ 재무 {fin.get(r.ticker)}" for r in cls.itertuples()
            if r.ticker in fin.index and str(fin[r.ticker]) != r.rcept_no]
    out.append(Check("분류", "분류·재무 보고서 일치", "실패" if diff else "통과",
                     "; ".join(diff) if diff else "분류 근거와 재무가 같은 사업보고서"))
    return out


def _print_summary(label, meta, coe, g, result, groups, table, checks, as_of, compare=None) -> None:
    print("\n" + "=" * 72)
    print(headline(result))
    print(f"기준 기간: {meta['basis_period']} · 주가 기준일 {meta['as_of']} · 대상 {meta['n_members']}개사({label})")
    rf, erp = coe.risk_free, coe.equity_risk_premium
    print(f"r {_pct(coe.r, 3)} = 무위험금리 {rf.label()} + 베타 {coe.beta:g} × 주식위험프리미엄 {erp.label()}")
    gap = rf.gap_days(as_of)
    if gap or rf.provisional:
        print(f"  ※ 무위험금리 기준일 {rf.as_of} ↔ 주가 기준일 {as_of}: {gap:+d}일 차이"
              + (" · 임시값(주가 기준일 값으로 교체 예정)" if rf.provisional else ""))
    print(f"g {g.label()} · 후보 < {result.config.candidate_ratio:g}, "
          f"할인 정당 ≥ {result.config.justified_ratio:g}, min_peers {result.config.min_peers}")
    for key, grp in result.peer_groups.items():
        fb = f" · 대체 경로 {list(grp.fallback_paths.values())}" if grp.fallback_used else ""
        print(f"비교집단 {key}: 유효 표본 {grp.n}개{fb}")

    print("\n그룹별 중앙값 (판정은 대상 전체 기준, 그룹 중앙값은 참고)")
    print(f"  {'그룹':<8}{'대상':>5}{'유효':>5}{'PBR':>9}{'ROE':>9}{'PER':>9}")
    for r in groups.itertuples():
        note = "  ※ 표본 1개" if r.n_valid == 1 else ""
        print(f"  {r.group:<8}{r.n_members:>5}{r.n_valid:>5}{_x(r.median_pbr):>9}{_pct(r.median_roe):>9}{_x(r.median_per):>9}{note}")
    for name, n in groups.attrs.get("skipped", {}).items():
        print(f"  ※ {name} {n}개사는 그룹 중앙값에서 빼고 전체 판정·전체 중앙값에는 넣음")

    print("\n종목별 판정 (PBR 오름차순)")
    print(f"  {'종목':<14}{'그룹':<8}{'ROE':>8}{'PBR':>8}{'정당PBR':>9}{'실제/정당':>9}{'시가총액':>14}  판정")
    for r in table.sort_values("pbr", na_position="last").itertuples():
        ratio = "-" if pd.isna(r.ratio) or math.isinf(r.ratio) else f"{r.ratio * 100:.0f}%"
        flag = f" [{r.universe_flags}]" if isinstance(getattr(r, "universe_flags", ""), str) and r.universe_flags else ""
        print(f"  {r.name[:12]:<14}{r.group:<8}{_pct(r.roe):>8}{_x(r.pbr):>8}{_x(r.justified_pbr):>9}"
              f"{ratio:>9}{_eok(r.market_cap):>14}  {r.verdict}: {r.reason}{flag}")

    if compare is not None:
        counts = compare.attrs["counts"]
        print(f"\n판정 분포: 비교 r {_pct(compare.attrs['r_other'], 2)} → 이번 r {_pct(compare.attrs['r_base'], 2)} (g·임계값·데이터 동일)")
        for v, row in counts.iterrows():
            print(f"  {v:<14}{row['other']:>4} → {row['base']:>3}")
        changed = compare[compare["kind"] == "판정"]
        print("  판정이 바뀐 종목: " + (", ".join(f"{x.name}({x.verdict_other} → {x.verdict_base})" for x in changed.itertuples()) or "없음"))
        for x in compare[compare["kind"] == "사유"].itertuples():
            print(f"  사유만 바뀐 종목: {x.name}({x.verdict_base}) '{x.reason_other}' → '{x.reason_base}'")

    s = summarize(checks)
    print(f"\n검증: 통과 {s['통과']} · 경고 {s['경고']} · 실패 {s['실패']}")
    for c in checks:
        if c.status != "통과":
            print(f"  [{c.status}] {c.category}/{c.name}: {c.reason}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m screener.collect", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan-industry", help="상장사 업종코드 스캔")
    s.add_argument("--out", type=Path, default=DEFAULT_SCAN_PATH)
    s.add_argument("--min-interval", type=float, default=0.1)
    s.set_defaults(func=cmd_scan_industry)

    c = sub.add_parser("screen", help="업종 수집 + 스크리닝")
    c.add_argument("--universe", default="cosmetics")
    c.add_argument("--fy", type=int, required=True, help="재무 기준 사업연도")
    c.add_argument("--as-of", required=True, help="주가·주식 수 기준일 YYYY-MM-DD")
    c.add_argument("--rf", type=float, required=True, help="무위험금리(소수, 예 0.03)")
    c.add_argument("--rf-source", required=True, help="무위험금리 출처")
    c.add_argument("--rf-date", required=True, help="무위험금리 기준일")
    c.add_argument("--rf-provisional", action="store_true", help="무위험금리가 확정 전 임시값(출력에 표시)")
    c.add_argument("--compare-r", type=float, default=0.09, help="판정 분포 비교용 r(기본 9%%). 끄려면 음수")
    c.add_argument("--erp", type=float, required=True, help="주식위험프리미엄(소수)")
    c.add_argument("--erp-source", required=True)
    c.add_argument("--erp-date", required=True)
    c.add_argument("--g", type=float, required=True, help="장기 성장률(소수)")
    c.add_argument("--g-source", default="사용자 가정")
    c.add_argument("--g-date", default=None, help="기본값: --as-of")
    c.add_argument("--price-csv", type=Path, default=None, help="수기 종가 CSV(ticker, close, trade_date)")
    c.add_argument("--industry-scan", default=str(DEFAULT_SCAN_PATH))
    c.add_argument("--out-dir", default="output/screening")
    c.set_defaults(func=cmd_screen)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
