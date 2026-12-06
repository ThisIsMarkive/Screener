# Screener

English · [한국어](README.md)

A Python analysis engine that turns an undervaluation call into numbers you can check.

> Which companies trade cheaply relative to their earnings?
> Is that discount justified?
> What long-term profitability does today's share price assume?

It answers these with two tools.
1. **Industry screen**: pick companies with a low P/B within an industry and test the discount against the justified P/B = (ROE − g) / (r − g).
2. **Company valuation**: compute ROIC, WACC and DCF the McKinsey way, and back out the long-term ROE implied by today's price.

## Example: Korean cosmetics, 27 companies (as of 2026-12-02)

![Industry screening report](docs/figures/report_screening_en.png)

- Of the 13 companies below the industry median P/B, **none is cheap relative to its profitability.** Eight earn an ROE below the cost of equity; five are loss-making.
- The first candidate (Tonymoly) appears only if the cost of equity falls from 12.13% to **below 6.80%**.

![Company valuation report](docs/figures/report_company_en.png)

- Cosmax trades at 6.87x book, more than three times its justified 2.16x. The price assumes a **long-term ROE of 71.6%** (FY2025 ROIC 15.5%).

Financials are as reported in FY2025 annual reports. The cost of equity combines a 3.930% risk-free rate and an 8.2% risk premium; long-term growth is 2%. The DCF uses illustrative defaults and is not an investment opinion. Full report: [`docs/report/index.html`](docs/report/index.html) (in Korean)

## Structure
| Part | Contents | Status |
|---|---|---|
| `valuation/` | Justified P/B·P/E and inversion, ROE decomposition, ROIC and invested capital, WACC, DCF and economic profit | Verified |
| `screening/` | Industry medians; candidate / watch / excluded / not tested; peer groups | Verified |
| `data/` | DART financial statements and filing text, closing prices (FinanceDataReader) | Verified |
| `report/` | HTML report, figures | Verified |
| Extensions | Trailing four quarters, one-off normalisation, full market | In progress |

## Run
```bash
pip install -e ".[dev]"
python -m pytest -q
python -m screener.report --sample      # report from sample data
```

Live data needs a [DART OpenAPI](https://opendart.fss.or.kr) key in `DART_API_KEY`.

```bash
pip install -e ".[data]"
python -m screener.collect screen --universe cosmetics --fy 2025 --as-of 2026-12-02 \
  --rf 0.0393 --rf-source "KTB 10y" --rf-date 2026-12-02 \
  --erp 0.082 --erp-source "KICPA" --erp-date 2026-06-30 --g 0.02
python -m screener.report               # report and figures
python -m screener.verification         # filing check table
```

## Method
**Test** (companies below the industry median P/B only)

| Result | Rule |
|---|---|
| Candidate | Actual P/B < 60% of justified P/B |
| Watch | 60% to under 80% |
| Excluded | 80% or more: the discount is explained by profitability |
| Not tested | ROE ≤ 0 |

ROE is net income to owners ÷ average owners' equity; P/B is market cap ÷ year-end owners' equity. Consolidated statements first.

**Company valuation** (McKinsey, *Valuation*): split operating from non-operating assets to get invested capital and ROIC, value the enterprise with an explicit forecast and a key-value-driver continuing value, then bridge to equity value with non-operating assets and net debt.

## Verification
| Item | Result |
|---|---|
| Justified multiples and inversion | Identities (P/B = 1 when ROE = r, round trip) within 1e-12 |
| DCF vs economic profit | Enterprise values within 1e-8 across 400 random inputs |
| DCF vs Damodaran's public model | Same inputs: yearly FCFF, continuing value and value per share within 1e-9 |
| DART data vs annual reports | 30 items across 5 companies match |
| Checks on every run | Balance-sheet identities, classification quotes against filing text, results recomputed |

Assumption sources, classification rules and the filing check table are in [`docs/DETAILS.md`](docs/DETAILS.md).

## Limitations
- Uses reported annual figures without normalising one-off items.
- Results are sensitive to the cost of equity.
- Five companies are checked against filing text; the rest pass only the automatic balance-sheet checks.
- Non-operating financial assets are read only from the short- and long-term financial asset lines.
- A beta of 1 is used when the regression beta fails the quality bar (R² ≥ 0.10, t ≥ 2).

## References
- Koller, Goedhart & Wessels, *Valuation: Measuring and Managing the Value of Companies*, McKinsey & Company
- Aswath Damodaran, [Valuation spreadsheets](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/spreadsh.htm) (`fcffsimpleginzu.xlsx`)
- Korean Institute of Certified Public Accountants, 2026 Valuation Forum (market risk premium study)
- Financial Supervisory Service DART OpenAPI, FinanceDataReader
