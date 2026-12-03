"""공시 원문 대조 실행.

``python -m screener.verification`` → ``docs/verification/filing_check_fy{연도}.csv``·``.md``.
대상·연도는 ``config/verification.yaml``. DART 키(또는 원문·재무 캐시)가 필요하다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from screener.verification.filings import ITEMS, FilingCheck, compare, read_filing_values, statement_tables

CONFIG = Path(__file__).resolve().parents[3] / "config" / "verification.yaml"
SCREENING_FIELDS = {"net_income_owner": "net_income_owner", "equity_owner": "equity_owner_end"}
BS_ITEMS = ("equity_owner", "equity_owner_prior", "total_assets")


def run(cfg: dict, client=None) -> list[FilingCheck]:
    """대상 회사마다 DART 수집값(정규화)과 사업보고서 본문 재무제표 표를 대조한다."""
    from screener.data.account_map import load_account_map
    from screener.data.dart.client import DartClient
    from screener.data.dart.documents import main_xml
    from screener.data.dart.financials import fetch_annual, normalize
    from screener.screening.universe import load_universe

    client = client or DartClient()
    uni = {m.ticker: m for m in load_universe(cfg["universe"]).members}
    amap = load_account_map()
    fy = int(cfg["fiscal_year"])
    screening = None
    if cfg.get("screening_dir") and (Path(cfg["screening_dir"]) / "screening.csv").exists():
        screening = pd.read_csv(Path(cfg["screening_dir"]) / "screening.csv", dtype={"ticker": str}).set_index("ticker")
    out: list[FilingCheck] = []
    for ticker in cfg["tickers"]:
        m = uni[str(ticker)]
        ns = normalize(fetch_annual(client, m.corp_code, fy), amap)
        consolidated = ns.consolidation == "연결"
        tables = statement_tables(main_xml(client.get_document_zip(ns.rcept_no), ns.rcept_no), consolidated)
        vals = read_filing_values(tables, consolidated)
        for item, label in ITEMS:
            t = tables.get("bs" if item in BS_ITEMS else "is")
            unit = t.unit if t else 1.0
            collected = ns.value("equity_owner", "prior") if item == "equity_owner_prior" else ns.value(item)
            status, note = compare(collected, vals[item], unit)
            if screening is not None and item in SCREENING_FIELDS and ticker in screening.index:
                used = screening.at[ticker, SCREENING_FIELDS[item]]
                if pd.notna(used) and collected is not None and abs(float(used) - collected) > 0.5:
                    status, note = "불일치", f"{note}; 스크리닝 입력 {float(used):,.0f}원과 수집값이 다름".strip("; ")
            if not consolidated and item in ("net_income_owner", "equity_owner", "equity_owner_prior"):
                note = (note + "; " if note else "") + "별도재무제표: 지배주주 구분 없이 전체 값(스크리닝과 같은 처리)"
            out.append(FilingCheck(m.ticker, m.name, ns.rcept_no, ns.consolidation, item, label, collected,
                                   vals[item].value, t.unit_label if t else "", status, note, vals[item].row,
                                   vals[item].table))
    return out


def _eok(v: float | None) -> str:
    return "—" if v is None else f"{v / 1e8:,.1f}"


def to_markdown(checks: list[FilingCheck], cfg: dict) -> str:
    """검증 표(README 근거)."""
    n = len(checks)
    ok = sum(c.status == "일치" for c in checks)
    lines = [
        f"# 공시 원문 대조 FY{cfg['fiscal_year']}",
        "",
        "DART OpenAPI(XBRL)로 수집해 스크리닝에 쓴 값을 각 사 사업보고서 본문 'III. 재무에 관한 사항'의 재무제표 표와 대조했다.",
        "연결재무제표가 있으면 연결, 없으면 별도. 당기 열의 금액을 읽고 표 단위의 반올림 범위 안이면 일치로 본다.",
        "생성: `python -m screener.verification` (대상: `config/verification.yaml`).",
        "",
        f"**결과: {n}개 항목 중 {ok}개 일치**" + ("" if ok == n else f", {n - ok}개는 아래 '불일치·미확인' 참고"),
        "",
        "| 회사 | 재무제표 | 접수번호 | " + " | ".join(lab for _, lab in ITEMS) + " |",
        "|---|---|---|" + "---|" * len(ITEMS),
    ]
    by = {}
    for c in checks:
        by.setdefault((c.name, c.consolidation, c.rcept_no), {})[c.item] = c
    for (name, cons, rc), items in by.items():
        cells = []
        for item, _ in ITEMS:
            c = items[item]
            mark = "✓" if c.status == "일치" else "✗" if c.status == "불일치" else "?"
            cells.append(f"{_eok(c.filing if c.filing is not None else c.collected)} {mark}")
        lines.append(f"| {name} | {cons} | {rc} | " + " | ".join(cells) + " |")
    lines += ["", "금액 단위: 억 원(원문 값). ✓ 일치, ✗ 불일치, ? 원문 미확인.", ""]
    bad = [c for c in checks if c.status != "일치"]
    lines += ["## 불일치·미확인", ""]
    lines += [f"- {c.name} {c.label}: {c.status}. {c.note}" for c in bad] or ["없음."]
    notes = sorted({c.note for c in checks if c.status == "일치" and c.note})
    if notes:
        lines += ["", "## 참고", ""] + [f"- {x}" for x in notes]
    lines += ["", "## 원문 인용(행 그대로)", "", "| 회사 | 항목 | 표 | 원문 행(당기 · 전기 · 전전기) |", "|---|---|---|---|"]
    for c in checks:
        row = (c.row or "—").replace("|", "·")
        lines.append(f"| {c.name} | {c.label} | {c.table or '—'} | {row} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m screener.verification", description="공시 원문 대조")
    p.add_argument("--config", default=str(CONFIG))
    args = p.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    checks = run(cfg)
    out = Path(cfg.get("out_dir", "docs/verification"))
    out.mkdir(parents=True, exist_ok=True)
    stem = f"filing_check_fy{cfg['fiscal_year']}"
    pd.DataFrame([c.__dict__ for c in checks]).to_csv(out / f"{stem}.csv", index=False)
    (out / f"{stem}.md").write_text(to_markdown(checks, cfg), encoding="utf-8")
    ok = sum(c.status == "일치" for c in checks)
    print(f"공시 원문 대조: {len(checks)}개 항목 중 {ok}개 일치 → {out / stem}.md")
    for c in checks:
        if c.status != "일치":
            print(f"  {c.name} {c.label}: {c.status} {c.note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
