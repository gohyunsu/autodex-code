#!/usr/bin/env python3
"""Apply deterministic thesis layout and accessibility metadata to DOCX."""

from pathlib import Path
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.shared import Mm


IMAGE_DESCRIPTIONS = [
    "연속 다중 시점 6D 추적 기반 정밀 삽입 파이프라인",
    "손목 오차와 물체 파지 오차가 삽입 잔차로 전달되는 관계",
    "첫 번째 XY 보정 단계의 카메라 25322639 관측",
    "첫 번째 XY 보정 단계의 카메라 25322642 관측",
    "첫 번째 XY 보정 단계의 카메라 26053248 관측",
    "다섯 번째 XY 보정 단계의 카메라 25322639 관측",
    "다섯 번째 XY 보정 단계의 카메라 25322642 관측",
    "다섯 번째 XY 보정 단계의 카메라 26053248 관측",
    "Endpoint 기반 예비 실험의 XY 잔차 변화",
    "삽입 완료 후 카메라 25322639 관측",
    "삽입 완료 후 카메라 25322642 관측",
    "삽입 완료 후 카메라 26053248 관측",
]


def mark_table_header(table) -> None:
    row = table.rows[0]
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tblHeader") is None:
        header = OxmlElement("w:tblHeader")
        header.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val", "true")
        tr_pr.append(header)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: finalize_docx.py INPUT.docx OUTPUT.docx")

    source = Path(sys.argv[1])
    output = Path(sys.argv[2])
    document = Document(source)

    for section in document.sections:
        section.page_width = Mm(210)
        section.page_height = Mm(297)
        section.top_margin = Mm(30)
        section.bottom_margin = Mm(18)
        section.left_margin = Mm(25)
        section.right_margin = Mm(25)

    for table in document.tables:
        if table.rows:
            mark_table_header(table)

    doc_properties = document.core_properties
    doc_properties.title = "대칭 원기둥 페그-홀 조립을 위한 연속 다중 시점 6D 추적 기반 자세 보정"
    doc_properties.subject = "Continuous multi-view 6D tracking-based pose correction for symmetric cylindrical peg-in-hole assembly"
    doc_properties.author = "고현수"

    image_nodes = document.element.body.xpath(".//wp:docPr")
    if len(image_nodes) != len(IMAGE_DESCRIPTIONS):
        raise RuntimeError(
            f"expected {len(IMAGE_DESCRIPTIONS)} images, found {len(image_nodes)}; "
            "update IMAGE_DESCRIPTIONS before exporting"
        )
    for node, description in zip(image_nodes, IMAGE_DESCRIPTIONS):
        node.set("descr", description)
        node.set("title", description)

    document.save(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
