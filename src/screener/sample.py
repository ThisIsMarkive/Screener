"""예시 데이터 (모두 가상).

기업명과 수치는 모두 예시이며 실제 기업이 아니다. 금액은 원(KRW) 단위로 저장한다.
예시 기본 표에 없는 값(총자산, 비지배지분 등)은 듀퐁·검증 예시를 위해 추가한 가상의 값이며
SAMPLE_ADDED_FIELDS에 이름을 기록한다.
"""

from __future__ import annotations

import pandas as pd

EOK = 100_000_000
"""1억 원."""

SAMPLE_NOTE = "예시 데이터입니다. 기업명과 수치는 모두 가상의 값입니다."
SAMPLE_AS_OF = "2026-11-27"
SAMPLE_SECTOR = "화학"
SAMPLE_R = 0.09
SAMPLE_G = 0.02

# (기업명, ROE %, PBR, 일회성 플래그) — 예시 기업 목록
_FIRMS: list[tuple[str, float, float, str]] = [
    ("가나화학", 10.0, 0.48, ""),
    ("다라소재", 12.5, 0.62, ""),
    ("마바케미칼", 8.8, 0.55, ""),
    ("사아정밀화학", 3.1, 0.38, ""),
    ("자차유화", 2.0, 0.41, ""),
    ("카타폴리머", 21.0, 0.45, "순이익이 영업이익의 3.2배 (일회성 이익)"),
    ("파하소재", -1.5, 0.33, ""),
    ("한빛켐", 6.0, 0.70, ""),
    ("누리화학", 7.2, 0.82, ""),
    ("동해소재", 5.5, 0.66, ""),
    ("서진케미칼", 9.5, 1.05, ""),
    ("태성유화", 11.0, 1.25, ""),
    ("우림첨단소재", 13.5, 1.55, ""),
    ("상아화학", 4.5, 0.58, ""),
    ("초원폴리텍", 8.0, 0.90, ""),
    ("백두화학", 6.8, 0.75, ""),
    ("미래소재", 15.0, 1.90, ""),
    ("청람케미칼", 10.5, 1.15, ""),
    ("대명화학", 7.5, 0.95, ""),
    ("광성소재", 5.0, 0.62, ""),
    ("은하유화", 9.0, 0.98, ""),
    ("새솔첨단", 12.0, 1.35, ""),
    ("금호정밀", 3.8, 0.52, ""),
    ("온누리화학", 6.5, 0.85, ""),
]


def screening_frame() -> pd.DataFrame:
    """스크리닝 입력 표(24개사). ticker는 S01~S24 가상 코드, ROE는 소수."""
    return pd.DataFrame(
        {
            "ticker": [f"S{i + 1:02d}" for i in range(len(_FIRMS))],
            "name": [f[0] for f in _FIRMS],
            "sector": SAMPLE_SECTOR,
            "roe": [f[1] / 100 for f in _FIRMS],
            "pbr": [f[2] for f in _FIRMS],
            "flags": [f[3] for f in _FIRMS],
        }
    )


# 기업 리포트 예시: 가나화학
COMPANY = {
    "ticker": "S01",
    "name": "가나화학",
    "market_cap": 2352 * EOK,
    "price": 24_000,
    "equity": 4900 * EOK,  # 2025년 말 지배주주 자본
    "normal_roe": 0.10,
    "reported_roe": 820 / 4900,
    "pbr": 0.48,
    "net_income_reported": 820 * EOK,
    "net_income_normal": 490 * EOK,
    "fiscal_year_end": "2025-12-31",
}

# 이익 정상화 워터폴 (항목, 금액, 종류) — t: 합계 막대, d: 조정 항목
NORMALIZATION_STEPS: list[tuple[str, float, str]] = [
    ("보고 순이익", 820 * EOK, "t"),
    ("유형자산 처분이익", -310 * EOK, "d"),
    ("일회성 지분법이익", -60 * EOK, "d"),
    ("손상차손 (일회성 비용)", 40 * EOK, "d"),
    ("정상 순이익", 490 * EOK, "t"),
]

# 5년 실적 (연도, 매출, 영업이익, 지배주주 순이익, 정상 순이익) — 억 원 → 원
FIVE_YEAR: list[tuple[int, float, float, float, float]] = [
    (y, s * EOK, o * EOK, ni * EOK, nn * EOK)
    for y, s, o, ni, nn in [
        (2021, 5120, 410, 330, 330),
        (2022, 5890, 520, 400, 400),
        (2023, 5410, 380, 300, 300),
        (2024, 5650, 445, 370, 370),
        (2025, 6020, 512, 820, 490),
    ]
]


def equity_for_year(year: int) -> float:
    """예시 규칙의 연말 지배주주 자본(2025년 4,900억에서 해마다 180억씩 뺌)."""
    return (4900 - (2025 - year) * 180) * EOK


# 듀퐁 예시용으로 추가한 가상의 값 
SAMPLE_ADDED_FIELDS = ("total_assets", "nci")
TOTAL_ASSETS = {2023: 8200 * EOK, 2024: 8600 * EOK, 2025: 9000 * EOK}
NCI = {2023: 140 * EOK, 2024: 145 * EOK, 2025: 150 * EOK}

# 컨센서스 입력 예시 (출처, 유형, 입력일, 대상 회계연도 말, 순이익)
CONSENSUS: list[tuple[str, str, str, str, float]] = [
    ("증권사 A 리포트", "single_broker", "2026-11-12", "2027-12-31", 540 * EOK),
    ("증권사 C 리포트", "single_broker", "2026-11-20", "2027-12-31", 510 * EOK),
    ("내 전망", "own_view", "2026-11-30", "2027-12-31", 600 * EOK),
]

# 검증 패널 시연용으로 의도적으로 넣은 잘못된 입력: 대상 기간이 이미 확정된 2025 회계연도
CONSENSUS_INTENTIONAL_ERROR: tuple[str, str, str, str, float] = (
    "증권사 D 리포트 (의도적 오류 예시)", "single_broker", "2026-11-25", "2025-12-31", 830 * EOK,
)

# 투자 논제 예시 (실제 사용 시 data/private/thesis/{ticker}.yaml에 둔다)
THESIS_EXAMPLE = {
    "claim": "정상 ROE 10% 수준이 유지되면 PBR 0.48배는 과도한 할인이다.",
    "supporting": ["5년 정상 ROE가 7~10% 범위에서 유지", "순차입금 부담이 낮음(예시)"],
    "opposing": ["업황 하락기에 ROE가 6% 아래로 내려간 적이 있음", "증설 투자 부담 가능성"],
    "change_conditions": ["2026년 정상 ROE가 6% 미만", "대규모 증설 발표로 투하자본 급증"],
    "next_review": "2027-03-31",
}
