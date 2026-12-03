"""DART 계정 매핑 표 (`config/account_map.yaml`).

표준 계정 ID를 먼저 찾고, 없으면 계정명(공백 무시 정확 일치)으로 찾는다.
부분 일치는 쓰지 않는다("비지배지분"이 "비지배지분에 귀속되는 …"과 섞이지 않게).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_ACCOUNT_MAP_PATH = Path(__file__).resolve().parents[3] / "config" / "account_map.yaml"
VALID_STATEMENTS = frozenset({"BS", "IS", "CIS", "CF", "SCE"})


def normalize_name(name: str) -> str:
    """계정명 비교용: 공백 제거."""
    return "".join(str(name).split())


@dataclass(frozen=True)
class FieldSpec:
    """표준 항목 하나의 매핑 규칙.

    Attributes:
        name: 표준 항목 이름(예: ``equity_owner``).
        statements: 찾을 재무제표 구분(앞이 우선).
        ids: 표준 계정 ID 후보.
        names: 계정명 후보(공백 제거 후 정확 일치).
        owner_only: 지배주주 귀속 항목 여부.
        fallback: 별도재무제표처럼 지배주주 구분이 없을 때 대신 쓸 항목.
        required: 스크리닝 필수 항목 여부.
    """

    name: str
    statements: tuple[str, ...]
    ids: tuple[str, ...]
    names: tuple[str, ...]
    owner_only: bool = False
    fallback: str | None = None
    required: bool = False


@dataclass(frozen=True)
class AccountMap:
    """표준 항목 이름 → 매핑 규칙."""

    fields: Mapping[str, FieldSpec]

    def __getitem__(self, key: str) -> FieldSpec:
        return self.fields[key]

    @property
    def required(self) -> tuple[str, ...]:
        """필수 항목 이름."""
        return tuple(k for k, v in self.fields.items() if v.required)


def load_account_map(path: str | Path = DEFAULT_ACCOUNT_MAP_PATH) -> AccountMap:
    """매핑 표를 읽고 검증한다.

    Raises:
        ValueError: 알 수 없는 재무제표 구분, 없는 fallback 항목, ID·계정명이 모두 빈 항목.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    specs: dict[str, FieldSpec] = {}
    for name, spec in (raw.get("fields") or {}).items():
        statements = tuple(spec.get("statements") or ())
        bad = set(statements) - VALID_STATEMENTS
        if bad or not statements:
            raise ValueError(f"{name}: 재무제표 구분 오류 {sorted(bad) or '(비어 있음)'}")
        ids = tuple(spec.get("ids") or ())
        names = tuple(normalize_name(n) for n in (spec.get("names") or ()))
        if not ids and not names:
            raise ValueError(f"{name}: ids와 names가 모두 비어 있음")
        specs[name] = FieldSpec(
            name=name,
            statements=statements,
            ids=ids,
            names=names,
            owner_only=bool(spec.get("owner_only", False)),
            fallback=spec.get("fallback"),
            required=bool(spec.get("required", False)),
        )
    for s in specs.values():
        if s.fallback is not None and s.fallback not in specs:
            raise ValueError(f"{s.name}: fallback {s.fallback!r}가 매핑 표에 없음")
    return AccountMap(fields=specs)
