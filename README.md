# Screener

[English](README.en.md) · 한국어

저평가 판단을 검산 가능한 숫자로 바꾸는 Python 분석 엔진.

> 실적에 비해 가격이 낮은 기업은 어디인가?
> 그 할인은 정당한가?
> 현재 주가는 어떤 장기 수익성을 가정하는가?

이 질문에 두 가지 도구로 답함.
1. **업종 스크리닝**: 업종 안에서 PBR이 낮은 기업을 고르고, 정당 PBR = (ROE − g) / (r − g)과 비교해 할인이 정당한지 판정.
2. **기업 밸류에이션**: 맥킨지 방식으로 ROIC·WACC·DCF를 계산하고, 현재 주가가 가정하는 장기 ROE를 역산.

## 결과 예시: 한국 화장품 업종 27개사 (2026-12-02 기준)

![업종 스크리닝 리포트](docs/figures/report_screening.png)

- 업종 중앙값보다 PBR이 낮은 13개사 중 **수익성에 비해 싼 기업은 없음.** 8개사는 ROE가 자기자본비용보다 낮고, 5개사는 적자.
- 자기자본비용이 12.13%에서 **6.80% 미만으로 내려가야** 첫 후보(토니모리) 등장.

![기업 밸류에이션 리포트](docs/figures/report_company.png)

- 코스맥스의 PBR 6.87배는 정당 PBR 2.16배의 세 배 이상. 현재 주가는 **장기 ROE 71.6%**를 가정(FY2025 ROIC 15.5%).

재무는 FY2025 사업보고서 보고 숫자. 자기자본비용은 무위험금리 3.930%와 위험프리미엄 8.2%의 합, 장기성장률은 2%. DCF는 예시용 기본 가정이며 투자 의견이 아님. 전체 리포트: [`docs/report/index.html`](docs/report/index.html)

## 구성
| 부분 | 내용 | 상태 |
|---|---|---|
| `valuation/` | 정당 PBR·PER과 역산, ROE 분해, ROIC·투하자본, WACC, DCF·경제적 이익 | 검증 완료 |
| `screening/` | 업종 중앙값, 후보·관찰·제외·판정 불가, 업종 내 그룹 분류 | 검증 완료 |
| `data/` | DART 재무제표·공시 원문, 종가(FinanceDataReader) | 검증 완료 |
| `report/` | HTML 리포트, 그림 | 검증 완료 |
| 확장 | 최근 4개 분기(TTM), 일회성 손익 정상화, 전 종목 | 진행 중 |

## 실행
```bash
pip install -e ".[dev]"
python -m pytest -q
python -m screener.report --sample      # 예시 데이터로 리포트 생성
```

실데이터는 [DART OpenAPI](https://opendart.fss.or.kr) 인증키를 환경변수 `DART_API_KEY`에 넣어야 실행됨.

```bash
pip install -e ".[data]"
python -m screener.collect screen --universe cosmetics --fy 2025 --as-of 2026-12-02 \
  --rf 0.0393 --rf-source "국고채 10년" --rf-date 2026-12-02 \
  --erp 0.082 --erp-source "한국공인회계사회" --erp-date 2026-06-30 --g 0.02
python -m screener.report               # 리포트·그림
python -m screener.verification         # 공시 원문 대조표
```

## 방법
**판정** (업종 중앙값보다 PBR이 낮은 기업만)

| 판정 | 기준 |
|---|---|
| 후보 | 실제 PBR < 정당 PBR의 60% |
| 관찰 | 60% 이상 80% 미만 |
| 제외 | 80% 이상. 할인이 수익성으로 설명됨 |
| 판정 불가 | ROE ≤ 0 |

ROE는 지배주주 순이익 ÷ 평균 지배주주 자본, PBR은 시가총액 ÷ 기말 지배주주 자본. 연결재무제표 우선.

**기업 밸류에이션** (McKinsey, *Valuation*): 영업자산과 비영업자산을 나눠 투하자본과 ROIC 산출. 명시적 예측기간과 잔존가치(key value driver)로 기업가치를 계산하고, 비영업자산과 순차입금을 반영해 주주가치로 환산.

## 검증 요약
| 항목 | 결과 |
|---|---|
| 정당 배수·역산 | 항등식(ROE = r이면 PBR 1, 왕복 역산) 1e-12 이내 |
| DCF vs 경제적 이익 | 무작위 입력 400건에서 기업가치 1e-8 이내 |
| DCF vs Damodaran 공개 모형 | 같은 입력으로 연도별 FCFF·잔존가치·주당가치 상대오차 1e-9 이내 |
| DART 수집값 vs 사업보고서 | 5개사 30개 항목 일치 |
| 매 실행 자동 점검 | 대차·지배+비지배 항등식, 분류 근거 원문 대조, 판정 재계산 |

가정 출처, 분류 기준, 원문 대조 표는 [`docs/DETAILS.md`](docs/DETAILS.md) 참고.

## 미비점
- 일회성 손익을 정상화하지 않은 연간 보고 숫자 사용.
- 판정은 자기자본비용 가정에 민감.
- 공시 원문 대조는 5개사이고, 나머지는 대차 항등식 자동 점검만 수행.
- 비영업 금융자산은 재무상태표의 단기·장기금융자산 계정만 반영.
- 회귀 베타가 품질 기준(R² ≥ 0.10, t ≥ 2)에 못 미치면 베타 1 사용.

## 참고
- Koller, Goedhart & Wessels, *Valuation: Measuring and Managing the Value of Companies*, McKinsey & Company
- Aswath Damodaran, [Valuation spreadsheets](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/spreadsh.htm) (`fcffsimpleginzu.xlsx`)
- 한국공인회계사회, 2026 가치평가 포럼(시장위험프리미엄 연구)
- 금융감독원 DART OpenAPI, FinanceDataReader
