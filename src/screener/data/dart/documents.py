"""공시 원문(document.xml)에서 절 텍스트 추출.

사업보고서 "II. 사업의 내용 > 주요 제품 및 서비스(또는 매출)" 절을 표는 셀을 ``|``로 이은 줄,
문단은 한 줄씩 텍스트로 바꾼다. 분류 근거(문구·비중)는 이 텍스트에서 인용하고,
``evidence_found``로 인용문이 원문에 실제로 있는지 대조한다.
"""

from __future__ import annotations

import html
import io
import re
import zipfile
from dataclasses import dataclass

from screener.data.dart.client import DartClient

PRODUCT_SECTION_KEYS = ("주요제품", "주요제품및서비스", "주요제품및매출")
FALLBACK_SECTION_KEYS = ("사업의내용",)
FALLBACK_MAX_LINES = 60

_TITLE = re.compile(r"<TITLE[^>]*>(.*?)</TITLE>", re.S)
_BLOCK = re.compile(r"<TR.*?</TR>|<P[^>]*>.*?</P>|<SPAN[^>]*>.*?</SPAN>", re.S)
_CELL = re.compile(r"<T[DHE][^>]*>(.*?)</T[DHE]>", re.S)
_TAG = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class Section:
    """추출한 절.

    Attributes:
        rcept_no: 접수번호.
        title: 절 제목(원문 그대로).
        lines: 텍스트 줄.
        matched: 찾은 방식("title" 제목 일치, "fallback" 상위 절 안에서 '주요 제품' 문단부터).
    """

    rcept_no: str
    title: str
    lines: tuple[str, ...]
    matched: str

    @property
    def text(self) -> str:
        """줄을 개행으로 이은 텍스트."""
        return "\n".join(self.lines)


def squash(text: str) -> str:
    """대조용: 공백 제거."""
    return re.sub(r"\s+", "", text)


def _clean(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub("", fragment))).strip()


def _lines(xml: str) -> list[str]:
    out: list[str] = []
    for block in _BLOCK.findall(xml):
        cells = _CELL.findall(block)
        line = " | ".join(c for c in (_clean(x) for x in cells) if c) if cells else _clean(block)
        if line and (not out or out[-1] != line):
            out.append(line)
    return out


def main_xml(data: bytes, rcept_no: str) -> str:
    """zip에서 본문 XML(``{rcept_no}.xml``, 없으면 가장 큰 파일)을 꺼낸다."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        name = f"{rcept_no}.xml" if f"{rcept_no}.xml" in names else max(names, key=lambda n: zf.getinfo(n).file_size)
        return zf.read(name).decode("utf-8", errors="replace")


def part_text(data: bytes, part: str) -> str:
    """zip 안 파일 하나(예: 연결감사보고서 ``{rcept_no}_00761.xml``)를 텍스트로 바꾼다(표 셀은 공백으로 이음).

    Raises:
        KeyError: zip에 그 파일이 없을 때.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml = zf.read(part).decode("utf-8", errors="replace")
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", xml))).strip()


def extract_section(xml: str, rcept_no: str, keys: tuple[str, ...] = PRODUCT_SECTION_KEYS) -> Section | None:
    """제목(공백 무시)에 keys 중 하나가 들어간 첫 절. 없으면 '사업의 내용' 절에서 '주요 제품' 문단부터.

    목차(TOC) 표에도 같은 문구가 있으므로 TITLE 태그만 기준으로 삼는다.
    """
    titles = [(m.start(), _clean(m.group(1))) for m in _TITLE.finditer(xml)]
    for i, (pos, title) in enumerate(titles):
        if any(k in squash(title) for k in keys):
            end = titles[i + 1][0] if i + 1 < len(titles) else len(xml)
            body = _lines(xml[pos:end])
            return Section(rcept_no, title, tuple(body[1:] if body and body[0] == title else body), "title")
    # 대체: 소규모 회사는 '사업의 개요' 하나에 모든 항목을 쓴다. '사업의 내용'부터 '재무에 관한 사항' 직전까지에서
    # '주요 제품' 문구가 처음 나오는 줄부터 FALLBACK_MAX_LINES줄을 취한다.
    for i, (pos, title) in enumerate(titles):
        if any(k in squash(title) for k in FALLBACK_SECTION_KEYS):
            end = next((p for p, t in titles[i + 1:] if "재무에관한사항" in squash(t)), len(xml))
            body = _lines(xml[pos:end])
            start = next((j for j, ln in enumerate(body) if "주요제품" in squash(ln)), None)
            if start is not None:
                return Section(rcept_no, title, tuple(body[start:start + FALLBACK_MAX_LINES]), "fallback")
    return None


def product_section(client: DartClient, rcept_no: str) -> Section | None:
    """사업보고서의 '주요 제품' 절(원문 캐시 사용)."""
    return extract_section(main_xml(client.get_document_zip(rcept_no), rcept_no), rcept_no)


def evidence_found(evidence: str, section_text: str, sep: str = "‖") -> list[str]:
    """인용문(sep로 여러 개)을 공백 무시로 원문에서 찾고, 못 찾은 인용문 목록을 돌려준다."""
    hay = squash(section_text)
    return [q.strip() for q in evidence.split(sep) if q.strip() and squash(q) not in hay]
