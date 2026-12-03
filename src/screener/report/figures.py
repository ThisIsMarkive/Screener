"""README용 matplotlib PNG (GitHub README는 HTML/JS를 렌더링하지 않음).

HTML 리포트와 같은 ReportContext에서 그려 수치가 어긋나지 않게 한다.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from screener.report.context import ReportContext  # noqa: E402
from screener.screening.classify import (  # noqa: E402
    VERDICT_CANDIDATE,
    VERDICT_EXCLUDED,
    VERDICT_LOSS,
    VERDICT_WATCH,
)

G1, G2, ACC, MUT, LINE = "#1f6e4a", "#82b89b", "#e8590c", "#5d6a63", "#dfe5e1"
EOK = 100_000_000
_KOREAN_FONTS = ("Noto Sans KR", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic",
                 "AppleGothic", "WenQuanYi Zen Hei")


def _setup_font() -> str | None:
    """설치된 한글 글꼴 중 첫 번째를 쓴다. 없으면 None(글자가 깨질 수 있음)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in _KOREAN_FONTS:
        if name in installed:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(colors=MUT)


def scatter_png(ctx: ReportContext, path: Path) -> None:
    """ROE–PBR 산점도."""
    t = ctx.screening.table
    r, g = ctx.r, ctx.g
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    roe = np.linspace(g + 0.0005, 0.21, 200)
    jp = (roe - g) / (r - g)
    keep = jp <= 2.1
    ax.plot(roe[keep] * 100, jp[keep], color=G1, lw=2.5, label="정당 PBR")
    b0, b1 = ctx.regression
    xs = np.array([-0.03, 0.21])
    ax.plot(xs * 100, b0 + b1 * xs, color=MUT, ls="--", lw=1, label="회귀선")
    med = t["peer_median_pbr"].iloc[0]
    ax.axhline(med, color=G2, lw=1)
    ax.text(21.5, med + 0.03, f"업종 중앙 PBR {med:.2f}", ha="right", color=MUT, fontsize=9)
    styles = {
        "중앙값 이상": dict(c=LINE, s=40),
        VERDICT_LOSS: dict(c=MUT, s=50, marker="x", linewidths=1.5),
        VERDICT_EXCLUDED: dict(facecolors="white", edgecolors=MUT, s=50, linewidths=1.5),
        VERDICT_WATCH: dict(c=G2, s=60),
        VERDICT_CANDIDATE: dict(c=ACC, s=80),
    }
    for v, st in styles.items():
        sub = t[t["verdict"] == v]
        if sub.empty:
            continue
        ax.scatter(sub["roe"] * 100, sub["pbr"], label=v, zorder=3, **st)
        for row in sub.itertuples():
            if v == VERDICT_CANDIDATE or row.flags:
                left = row.roe > 0.17
                ax.annotate(row.name + (" · 일회성" if row.flags else ""), (row.roe * 100, row.pbr),
                            xytext=(-6 if left else 6, -3), textcoords="offset points", fontsize=9,
                            ha="right" if left else "left",
                            color=ACC if v == VERDICT_CANDIDATE else MUT)
    ax.set(xlim=(-3, 23), ylim=(0, 2.1), xlabel="ROE (지배주주, 2025, %)", ylabel="PBR (배)")
    ax.set_title(ctx.headline_screen, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def multiples_png(ctx: ReportContext, path: Path) -> None:
    """실제 vs 정당 배수."""
    c = ctx.company
    items = [("PBR 실제", c["pbr"], ACC, 2), ("PBR 정당", c["justified_pbr"], G1, 2),
             ("PER 정상 이익", c["per_normal"], ACC, 1), ("PER 정당", c["justified_per"], G1, 1),
             ("PER 보고 이익", c["per_reported"], LINE, 1)][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.barh([i[0] for i in items], [i[1] for i in items], color=[i[2] for i in items])
    for k, (_, v, _, d) in enumerate(items):
        ax.text(v + 0.15, k, f"{v:.{d}f}배", va="center", fontsize=9)
    ax.set_xlim(0, max(i[1] for i in items) * 1.2)
    ax.set_xticks([])
    ax.set_title(ctx.headline_company, loc="left", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def waterfall_png(ctx: ReportContext, path: Path) -> None:
    """이익 정상화 워터폴(억 원)."""
    steps = ctx.normalization
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    run = 0.0
    for i, (label, v, kind) in enumerate(steps):
        v = v / EOK
        if kind == "t":
            bottom, height, color = 0.0, v, G1 if i else LINE
            run = v
        else:
            bottom, height = (run + v, -v) if v < 0 else (run, v)
            color = ACC if v < 0 else G2
            run += v
        ax.bar(i, height, bottom=bottom, color=color, width=0.6)
        ax.text(i, bottom + height + 12, f"{v:+,.0f}" if kind == "d" else f"{v:,.0f}",
                ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(steps)), [s[0].replace(" ", "\n", 1) for s in steps], fontsize=8)
    ax.set(ylim=(0, 950))
    ax.set_title("이익 정상화: 보고 순이익 → 정상 순이익 (억 원)", loc="left", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_pngs(ctx: ReportContext, out_dir: str | Path = "docs/figures") -> list[Path]:
    """PNG 3장을 만든다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    font = _setup_font()
    if font is None:
        import warnings

        warnings.warn("한글 글꼴을 찾지 못해 PNG의 한글이 깨질 수 있음", stacklevel=2)
    paths = [out / "screening_scatter.png", out / "company_multiples.png", out / "earnings_waterfall.png"]
    scatter_png(ctx, paths[0])
    multiples_png(ctx, paths[1])
    waterfall_png(ctx, paths[2])
    return paths


# --- 실데이터 ---------------------------------------------------------

_MARKERS = ("o", "s", "D", "P", "X", "*")
"""그룹 모양: 대상 목록의 그룹 순서대로 배정(HTML 산점도와 같은 순서). 미분류는 항상 ^."""


def _group_markers(groups) -> dict[str, str]:
    from screener.screening.universe import GROUP_UNCLASSIFIED

    named = [gname for gname in groups if gname != GROUP_UNCLASSIFIED]
    out = {gname: _MARKERS[i % len(_MARKERS)] for i, gname in enumerate(named)}
    out[GROUP_UNCLASSIFIED] = "^"
    return out


def live_scatter_png(ctx, path: Path) -> None:
    """실데이터 ROE–PBR 산점도. 색은 판정, 모양은 그룹. PBR 상한을 넘는 종목은 위 가장자리에 값 표시."""
    t = ctx.screening.table
    t = t[t["roe"].notna() & t["pbr"].notna()]
    r, g = ctx.r, ctx.g
    x_lo = min(-0.05, float(t["roe"].min()) - 0.03)
    x_hi = max(0.25, float(t["roe"].max()) + 0.05)
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
    xs = np.linspace(g + 1e-4, x_hi, 300)
    jp = (xs - g) / (r - g)
    from screener.screening.universe import FLAG_EXCEPTION, GROUP_UNCLASSIFIED

    cap = ctx.pbr_axis_cap
    markers = _group_markers(ctx.groups)
    keep = jp <= cap
    ax.plot(xs[keep] * 100, jp[keep], color=G1, lw=2.5, label=f"정당 PBR (r {r:.2%}, g {g:.0%})")
    med = float(t["peer_median_pbr"].iloc[0])
    ax.axhline(med, color=G2, lw=1)
    ax.text(x_hi * 100 - 1, med - 0.4, f"업종 중앙 PBR {med:.2f}", ha="right", color=MUT, fontsize=9)
    face = {VERDICT_CANDIDATE: ACC, VERDICT_WATCH: G2, VERDICT_EXCLUDED: "white", VERDICT_LOSS: MUT,
            "중앙값 이상": LINE}
    company = ctx.company.ticker if ctx.company else ""
    for (verdict, group), sub in t.groupby(["verdict", "group"]):
        y = np.minimum(sub["pbr"], cap * 0.97)
        ax.scatter(sub["roe"] * 100, y, marker=markers.get(group, _MARKERS[0]), s=55, zorder=3,
                   facecolors=face.get(verdict, LINE), edgecolors=MUT, linewidths=0.8)
        for row, yy in zip(sub.itertuples(), y):
            over = row.pbr > cap
            # PNG에는 미분류·기업 페이지·범위 밖 종목만 이름을 적는다(예외 포함 종목은 아래 각주)
            if over or row.group == GROUP_UNCLASSIFIED or row.ticker == company:
                label = f"{row.name} {row.pbr:.1f}배↑" if over else row.name
                x = row.roe * 100
                left = x > x_hi * 100 - 18
                ax.annotate(label, (x, yy), xytext=(-6 if left else 5, 4), textcoords="offset points",
                            fontsize=8, color=MUT, ha="right" if left else "left")
    exc = t[t["universe_flags"].str.contains(FLAG_EXCEPTION, regex=False, na=False)]
    if not exc.empty:
        note = ", ".join(f"{r.name}(ROE {r.roe:.1%}, PBR {r.pbr:.2f})" for r in exc.itertuples())
        why = f", {ctx.sector} 관련 매출 {ctx.min_share:.0%} 미만" if ctx.min_share is not None else ""
        fig.text(0.01, 0.01, f"{FLAG_EXCEPTION.rstrip(')')}{why}): {note}", fontsize=7.5, color=MUT)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=G1, lw=2.5, label=f"정당 PBR (r {r:.2%}, g {g:.0%})")]
    handles += [Line2D([], [], ls="", marker="o", markerfacecolor=face[v], markeredgecolor=MUT, label=v)
                for v in face if v in set(t["verdict"])]
    handles += [Line2D([], [], ls="", marker=m, markerfacecolor="white", markeredgecolor=MUT, label=gname)
                for gname, m in markers.items() if gname in set(t["group"])]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.set(xlim=(x_lo * 100, x_hi * 100), ylim=(0, cap),
           xlabel=f"ROE (지배주주, FY{ctx.fiscal_year}, %)", ylabel="PBR (배)")
    ax.set_title(f"{ctx.sector} {len(ctx.screening.table)}개사 · 기준일 {ctx.as_of}\n{ctx.headline_screen}",
                 loc="left", fontsize=10)
    _style(ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def live_multiples_png(ctx, path: Path) -> None:
    """기업 페이지: 실제 vs 정당 배수."""
    c = ctx.company
    items = [("PBR 실제", c.pbr, ACC), ("PBR 정당", c.justified_pbr, G1)]
    if c.per is not None:
        items += [("PER 실제", c.per, ACC), ("PER 정당", c.justified_per, G1)]
    items = items[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    ax.barh([i[0] for i in items], [i[1] for i in items], color=[i[2] for i in items])
    top = max(i[1] for i in items)
    for k, (_, v, _) in enumerate(items):
        ax.text(v + top * 0.01, k, f"{v:.2f}배", va="center", fontsize=9)
    ax.set_xlim(0, top * 1.2)
    ax.set_xticks([])
    ax.set_title(f"{c.headline}\n(r {ctx.r:.2%}, g {ctx.g:.0%}, FY{c.fiscal_year}, 종가 {c.price_date})",
                 loc="left", fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def live_dcf_png(ctx, path: Path) -> None:
    """기업 페이지: DCF 가치 구성(억 원). 예시용 기본 가정."""
    c = ctx.company
    d, x = c.dcf, c.dcf.inputs
    steps = [("예측기간\nFCF 현재가치", d.pv_fcf, "d"), ("잔존가치\n현재가치", d.pv_continuing_value, "d"),
             ("기업가치", d.enterprise_value, "t"), ("+ 비영업\n자산", x.nonoperating_assets, "d"),
             ("- 이자부\n부채", -x.net_debt, "d"), ("- 비지배\n지분", -x.minority_interest, "d"),
             ("주주가치", d.equity_value, "t")]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    run = 0.0
    for i, (label, v, kind) in enumerate(steps):
        v = v / EOK
        if kind == "t":
            bottom, height, color = 0.0, v, G1
            run = v
        else:
            bottom, height = (run + v, -v) if v < 0 else (run, v)
            color = ACC if v < 0 else G2
            run += v
        ax.bar(i, height, bottom=bottom, color=color, width=0.6)
        ax.text(i, bottom + height + run * 0.01 + 50, f"{v:,.0f}", ha="center", fontsize=8)
    ax.axhline(c.market_cap / EOK, color=MUT, ls=":", lw=1)
    ax.text(len(steps) - 0.5, c.market_cap / EOK, f"시가총액 {c.market_cap / EOK:,.0f}억", ha="right",
            va="bottom", fontsize=8, color=MUT)
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=8)
    ax.set_title(f"{c.name} DCF 가치 구성 (억 원) — 예시용 기본 가정이며 투자 의견이 아님\n"
                 f"매출성장률 = g {ctx.g:.0%}, 영업이익률·투하자본회전율 FY{c.fiscal_year} 유지, "
                 f"WACC {c.wacc.value:.2%}, RONIC = WACC", loc="left", fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_live_pngs(ctx, out_dir: str | Path = "docs/figures") -> list[Path]:
    """실데이터 PNG 3장(산점도, 기업 배수, DCF 구성)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if _setup_font() is None:
        import warnings

        warnings.warn("한글 글꼴을 찾지 못해 PNG의 한글이 깨질 수 있음", stacklevel=2)
    paths = [out / "screening_scatter.png"]
    live_scatter_png(ctx, paths[0])
    if ctx.company is not None:
        paths += [out / "company_multiples.png", out / "company_dcf.png"]
        live_multiples_png(ctx, paths[1])
        live_dcf_png(ctx, paths[2])
    return paths
