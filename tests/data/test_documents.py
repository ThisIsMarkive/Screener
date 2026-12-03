"""공시 원문 절 추출과 인용문 대조."""

from __future__ import annotations

import io
import zipfile

import pytest

from screener.data.dart.client import DartApiError
from screener.data.dart.documents import evidence_found, extract_section, main_xml, product_section

XML = """<?xml version="1.0" encoding="utf-8"?><DOCUMENT>
<TABLE><TR><TD>2. 주요 제품 및 서비스</TD><TD>17</TD></TR></TABLE>
<SECTION-1><TITLE ATOC="Y">II. 사업의 내용</TITLE>
<SECTION-2><TITLE ATOC="Y">1. 사업의 개요</TITLE><P>당사는 화장품을 만듭니다.</P></SECTION-2>
<SECTION-2><TITLE ATOC="Y">2. 주요 제품 및 서비스</TITLE>
<P>가. 주요 제품 현황</P>
<TABLE><TR><TD>사업부문</TD><TD>매출액</TD><TD>비율</TD></TR>
<TR><TD>화장품</TD><TD>1,000</TD><TD>80.0%</TD></TR>
<TR><TD>생활&amp;용품</TD><TD>250</TD><TD>20.0%</TD></TR></TABLE>
</SECTION-2>
<SECTION-2><TITLE ATOC="Y">3. 원재료 및 생산설비</TITLE><P>원재료</P></SECTION-2>
</SECTION-1><SECTION-1><TITLE ATOC="Y">III. 재무에 관한 사항</TITLE></SECTION-1></DOCUMENT>"""

XML_SMALL = """<DOCUMENT><SECTION-1><TITLE>II. 사업의 내용</TITLE>
<SECTION-2><TITLE>1. 사업의 개요</TITLE><P>개요 문단</P><P>가. 주요 제품 등의 현황</P>
<TABLE><TR><TD>스킨케어</TD><TD>83,226</TD></TR></TABLE></SECTION-2></SECTION-1>
<SECTION-1><TITLE>III. 재무에 관한 사항</TITLE><P>주요 제품 아님</P></SECTION-1></DOCUMENT>"""


def _zip(xml: str, rcept: str = "20260318000001") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{rcept}.xml", xml)
        z.writestr(f"{rcept}_00760.xml", "<DOCUMENT>감사보고서" + "x" * 5000 + "</DOCUMENT>")
    return buf.getvalue()


def test_extract_titled_section_ignores_toc_and_stops_at_next_title():
    sec = extract_section(main_xml(_zip(XML), "20260318000001"), "20260318000001")
    assert sec.matched == "title" and sec.title == "2. 주요 제품 및 서비스"
    assert sec.lines == ("가. 주요 제품 현황", "사업부문 | 매출액 | 비율", "화장품 | 1,000 | 80.0%", "생활&용품 | 250 | 20.0%")
    assert "원재료" not in sec.text


def test_main_xml_prefers_rcept_named_file_over_larger_attachment():
    assert "사업의 내용" in main_xml(_zip(XML), "20260318000001")


def test_fallback_inside_business_overview():
    sec = extract_section(XML_SMALL, "r")
    assert sec.matched == "fallback"
    assert sec.lines[0] == "가. 주요 제품 등의 현황" and "스킨케어 | 83,226" in sec.text
    assert "주요 제품 아님" not in sec.text
    assert extract_section("<DOCUMENT><TITLE>I. 회사의 개요</TITLE></DOCUMENT>", "r") is None


def test_evidence_found_whitespace_insensitive():
    text = "화장품 | 1,000 | 80.0%\n생활&용품 | 250 | 20.0%"
    assert evidence_found("화장품 | 1,000 | 80.0% ‖ 생활&용품|250|20.0%", text) == []
    assert evidence_found("화장품 | 1,000 | 81.0%", text) == ["화장품 | 1,000 | 81.0%"]


def test_product_section_uses_document_cache(make_client, fake_dart):
    fake_dart.add("document.xml", {"rcept_no": "20260318000001"}, _zip(XML))
    c = make_client()
    assert product_section(c, "20260318000001").title == "2. 주요 제품 및 서비스"
    product_section(c, "20260318000001")
    assert c.network_calls == 1


def test_document_error_and_corrupt_zip(make_client, fake_dart):
    fake_dart.add("document.xml", {"rcept_no": "1"}, {"status": "014", "message": "파일이 존재하지 않습니다"})
    with pytest.raises(DartApiError):
        make_client().get_document_zip("1")
    data = _zip(XML)
    fake_dart.add("document.xml", {"rcept_no": "2"}, data[: len(data) - 40])
    with pytest.raises(DartApiError):
        make_client().get_document_zip("2")


def test_part_text_reads_named_attachment():
    from screener.data.dart.documents import part_text

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("R_00761.xml", "<P>18. 차입금</P><TABLE><TR><TD>합 계</TD><TD>717,424,740,785</TD></TR></TABLE>")
    text = part_text(buf.getvalue(), "R_00761.xml")
    assert "합 계 717,424,740,785" in text
    with pytest.raises(KeyError):
        part_text(buf.getvalue(), "없음.xml")
