"""기업 페이지 가치평가 규칙(``config/valuation.yaml``) 읽기.

회사와 무관한 일반 규칙(비영업자산 분류, 영업자산 예외 규칙, 베타 품질 기준, DCF 기본 가정, 예측 세율)을
코드 상수 대신 설정 파일에서 읽는다. 회사별 금액은 ``config/company/{ticker}.yaml``에 두고, 그 값이 어느
규칙에 해당하는지만 표시한다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from screener.valuation.roic import ASSET_FIELDS, statutory_tax_rate

VALUATION_RULES_PATH = Path(__file__).resolve().parents[3] / "config" / "valuation.yaml"
_CLASSIFICATIONS = ("operating", "nonoperating")
_FREQUENCIES = ("W", "M")
_SUPPORTED_DCF = {"revenue_growth": ("g",), "ronic": ("wacc",)}
_HOLDABLE = ("operating_margin", "invested_capital_turnover")


@dataclass(frozen=True)
class AssetRule:
    """재무상태표 계정 하나의 투하자본 처리."""

    account: str
    field: str
    classification: str
    label: str


@dataclass(frozen=True)
class OperatingException:
    """비영업자산 계정 중 영업자산으로 남기는 금액의 규칙."""

    key: str
    label: str
    basis: str
    applies_to: tuple[str, ...]


@dataclass(frozen=True)
class BetaRule:
    """개별 베타 회귀와 품질 기준."""

    window_years: int
    frequency: str
    market_index: str
    market_index_label: str
    min_r_squared: float
    min_t: float
    min_observations: int
    fallback: float
    fallback_label: str

    def passes(self, r_squared: float, t_stat: float) -> bool:
        """R²·t 기준을 모두 넘는지."""
        return r_squared >= self.min_r_squared and t_stat >= self.min_t

    def describe(self) -> str:
        return f"R² ≥ {self.min_r_squared:.2f}, t ≥ {self.min_t:g}"


@dataclass(frozen=True)
class DcfRule:
    """DCF 기본 가정."""

    horizon_years: int
    revenue_growth: str
    hold_base_year: tuple[str, ...]
    ronic: str
    disclaimer: str
    sensitivity_step: float
    sensitivity_g: tuple[float, ...]


@dataclass(frozen=True)
class ValuationRules:
    """기업 페이지 규칙 한 벌."""

    assets: Mapping[str, AssetRule]
    operating_exceptions: Mapping[str, OperatingException]
    beta: BetaRule
    dcf: DcfRule
    forecast_tax_rate: float
    forecast_tax_year: int
    wacc_net_debt_deducts: tuple[str, ...]
    path: str

    @property
    def path_name(self) -> str:
        return f"config/{Path(self.path).name}"

    def classification(self) -> dict[str, str]:
        """투하자본 입력 항목 → 분류(엔진 invested_capital의 classification 인자)."""
        return {a.field: a.classification for a in self.assets.values()}

    def nonoperating_labels(self) -> str:
        return "·".join(a.label for a in self.assets.values() if a.classification == "nonoperating")


def load_valuation_rules(path: str | Path = VALUATION_RULES_PATH) -> ValuationRules:
    """규칙 파일을 읽고 검증한다.

    Raises:
        ValueError: 지원하지 않는 값, 엔진 항목과 맞지 않는 계정, 법정세율표와 다른 예측 세율.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    ic = raw["invested_capital"]
    assets = {k: AssetRule(k, str(v["field"]), str(v["classification"]), str(v["label"]))
              for k, v in ic["assets"].items()}
    bad = [a.account for a in assets.values() if a.field not in ASSET_FIELDS or a.classification not in _CLASSIFICATIONS]
    if bad:
        raise ValueError(f"{path}: 투하자본 자산 규칙이 엔진 항목·분류와 맞지 않음: {bad}")
    if set(ASSET_FIELDS) - {a.field for a in assets.values()}:
        raise ValueError(f"{path}: 분류가 없는 투하자본 자산 항목: {sorted(set(ASSET_FIELDS) - {a.field for a in assets.values()})}")
    exc = {}
    for k, v in (ic.get("operating_exceptions") or {}).items():
        e = OperatingException(k, str(v["label"]), str(v.get("basis", "")), tuple(v["applies_to"]))
        wrong = [a for a in e.applies_to if a not in assets or assets[a].classification != "nonoperating"]
        if wrong:
            raise ValueError(f"{path}: 예외 규칙 {k}의 대상은 비영업자산 계정이어야 함: {wrong}")
        exc[k] = e

    b = raw["beta"]
    beta = BetaRule(int(b["window_years"]), str(b["frequency"]), str(b["market_index"]), str(b["market_index_label"]),
                    float(b["min_r_squared"]), float(b["min_t"]), int(b["min_observations"]), float(b["fallback"]),
                    str(b["fallback_label"]))
    if beta.frequency not in _FREQUENCIES:
        raise ValueError(f"{path}: beta.frequency는 {_FREQUENCIES} 중 하나")

    d = raw["dcf"]
    dcf = DcfRule(int(d["horizon_years"]), str(d["revenue_growth"]), tuple(d["hold_base_year"]), str(d["ronic"]),
                  str(d["disclaimer"]), float(d["sensitivity_step"]), tuple(float(x) for x in d["sensitivity_g"]))
    for name, allowed in _SUPPORTED_DCF.items():
        if getattr(dcf, name) not in allowed:
            raise ValueError(f"{path}: dcf.{name}={getattr(dcf, name)!r}는 지원하지 않음(지원: {allowed})")
    if set(dcf.hold_base_year) != set(_HOLDABLE):
        raise ValueError(f"{path}: dcf.hold_base_year는 {list(_HOLDABLE)}만 지원")

    t = raw["forecast_tax"]
    rate, year = float(t["rate"]), int(t["statutory_year"])
    if not math.isclose(rate, statutory_tax_rate(year)):
        raise ValueError(f"{path}: 예측 세율 {rate:.1%} ≠ {year} 귀속 법정세율 {statutory_tax_rate(year):.1%}")
    net = tuple(raw["wacc"]["net_debt_deducts"])
    if [a for a in net if a not in assets or assets[a].classification != "nonoperating"]:
        raise ValueError(f"{path}: wacc.net_debt_deducts는 비영업자산 계정이어야 함: {list(net)}")
    return ValuationRules(assets, exc, beta, dcf, rate, year, net, str(path))
