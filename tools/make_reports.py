"""Generate editable reports from the course templates and local Markdown.

Usage: python tools/make_reports.py [01 02 ... 06 kr]
Install python-docx, markdown-it-py and Pillow. Use LibreOffice to export PDF.
"""
import argparse
import os
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from markdown_it import MarkdownIt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TITLES = {
    "01": "Примитивные операции над векторами. Сложение векторов",
    "02": "Обработка изображений на GPU. Сглаживание методом SSAA",
    "03": "Классификация изображений методом минимального расстояния",
    "04": "Метод Гаусса. Вычисление обратной матрицы",
    "05": "Сортировка чёт-нечет с предварительной битонической сортировкой",
    "06": "Моделирование и визуализация системы N взаимодействующих тел",
    "kr": "Обратная трассировка лучей (Ray Tracing) на GPU",
}
HARDWARE = (
    "Стенд измерений: AMD Ryzen 7 7800X3D, 8 ядер, 16 потоков; Ubuntu 24.04.2 LTS "
    "под WSL 2, доступно 59,4 ГиБ ОЗУ, виртуальный диск 1 ТиБ. "
    "NVIDIA GeForce RTX 4070 Ti SUPER: compute capability 8.9, 66 мультипроцессоров, "
    "16 ГиБ видеопамяти, 48 КиБ разделяемой памяти и 65 536 регистров на блок, "
    "64 КиБ константной памяти. Максимум 1024 нити в блоке; пределы координат блока "
    "1024 × 1024 × 64, сетки 2 147 483 647 × 65 535 × 65 535. Сборка из командной строки."
)


def style_run(run, size=12, bold=False, italic=False, font="Times New Roman"):
    run.font.name = font
    run.font.size = Pt(size)
    run.bold, run.italic = bold, italic
    run.font.color.rgb = RGBColor.from_string("000000")
    return run


def para(doc, before=0, after=6, align=WD_ALIGN_PARAGRAPH.LEFT):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = 1.13
    pf.widow_control = True
    return p


def cover(doc, key):
    # Keep the university text, title order and margins from the supplied template.
    uni, designation, institute = [doc.paragraphs[i].text for i in (0, 1, 3)]
    for el in list(doc._element.body):
        if el.tag != qn("w:sectPr"):
            doc._element.body.remove(el)
    center = WD_ALIGN_PARAGRAPH.CENTER
    for line in (uni, designation, institute):
        style_run(para(doc, after=4, align=center).add_run(line), 13, True)
    work = "Курсовая работа" if key == "kr" else f"Лабораторная работа № {int(key)}"
    style_run(para(doc, before=80, align=center).add_run(work), 17, True)
    style_run(para(doc, align=center).add_run("по курсу «ПГП / ТПП»"), 14)
    style_run(para(doc, before=20, align=center).add_run(TITLES[key]), 16, True)
    for i, line in enumerate(("Студент: Ибрагимов Далгат Магомедалиевич",
                              "Группа: М8О-408Б-23", "Преподаватель: А. Ю. Морозов")):
        p = para(doc, before=78 if i == 0 else 0, after=3)
        p.paragraph_format.left_indent = Cm(7.5)
        style_run(p.add_run(line), 13)
    style_run(para(doc, before=75, align=center).add_run("Москва, 2026"), 14)
    doc.add_page_break()


def figure(doc, base, token):
    path = (base / unquote(token.attrGet("src"))).resolve()
    with Image.open(path) as im:
        w, h = im.size
    width = min(15.6, 12.0*w/h)
    p = para(doc, before=5, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width))
    p = para(doc, after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    style_run(p.add_run(token.content), 10, italic=True)


def add_inline(p, children, base, size=12, bold=False):
    strong, em = False, False
    link = None
    for t in children or []:
        if t.type == "link_open":
            href = t.attrGet("href")
            if not urlsplit(href).scheme and not href.startswith("#"):
                href = quote(os.path.relpath(base / unquote(href), ROOT/"reports"), safe="/#")
            link = OxmlElement("w:hyperlink")
            link.set(qn("r:id"), p.part.relate_to(href, RT.HYPERLINK, is_external=True))
            p._p.append(link)
        elif t.type == "link_close":
            link = None
        elif t.type.startswith("strong_"):
            strong = t.type.endswith("_open")
        elif t.type.startswith("em_"):
            em = t.type.endswith("_open")
        elif t.type in ("softbreak", "hardbreak"):
            p.add_run(" " if t.type == "softbreak" else "\n")
        elif t.type in ("text", "code_inline"):
            code = t.type == "code_inline"
            run = style_run(p.add_run(t.content), size-1 if code else size, strong or bold, em,
                            "DejaVu Sans Mono" if code else "Times New Roman")
            if link is not None:
                run.underline = True
                link.append(run._r)


def add_body(doc, source):
    tokens = MarkdownIt("commonmark").enable("table").parse(source.read_text())
    i = 0
    list_depth = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "heading_open":
            title = tokens[i+1].content
            if token.tag != "h1":
                p = para(doc, before=10, after=5)
                p.paragraph_format.keep_with_next = True
                style_run(p.add_run(title), 14 if token.tag == "h2" else 12, True)
                if "аппаратное обеспечение" in title.lower() or "аппаратное и программное" in title.lower():
                    style_run(para(doc).add_run(HARDWARE))
            i += 2
        elif token.type in ("bullet_list_open", "ordered_list_open"):
            list_depth += 1
        elif token.type in ("bullet_list_close", "ordered_list_close"):
            list_depth -= 1
        elif token.type == "paragraph_open":
            children = tokens[i+1].children or []
            imgs = [t for t in children if t.type == "image"]
            words = [t for t in children if t.type != "image"]
            if any(t.content.strip() for t in words):
                p = para(doc)
                if list_depth:
                    p.paragraph_format.left_indent = Cm(.55)
                    p.add_run("•  ")
                add_inline(p, words, source.parent)
            for img in imgs:
                figure(doc, source.parent, img)
            i += 2
        elif token.type == "table_open":
            rows = []
            while tokens[i].type != "table_close":
                if tokens[i].type == "tr_open":
                    rows.append([])
                if tokens[i].type == "inline":
                    rows[-1].append(tokens[i].children)
                i += 1
            table = doc.add_table(rows=0, cols=len(rows[0]))
            props = table._tbl.tblPr
            borders = OxmlElement("w:tblBorders")
            for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
                line = OxmlElement("w:"+edge)
                for k, v in (("val","single"), ("sz","4"), ("color","C2C8CB")):
                    line.set(qn("w:"+k),v)
                borders.append(line)
            props.append(borders)
            for j,row in enumerate(rows):
                tr = table.add_row()
                if j == 0:
                    tr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                for contents,cell in zip(row,tr.cells):
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.keep_with_next = j == 0
                    add_inline(p, contents, source.parent, size=10, bold=j==0)
        elif token.type in ("code_block", "fence"):
            for line in token.content.splitlines():
                p = para(doc, after=0)
                style_run(p.add_run(line), 9, font="DejaVu Sans Mono")
        i += 1


def build(key):
    kr = key == "kr"
    template = "Шаблон отчета КР (КП).docx" if kr else "Шаблон отчета ЛР.docx"
    doc = Document(ROOT/"references"/template)
    doc.core_properties.title = TITLES[key]
    doc.core_properties.author = "Учебные материалы ПГП / ТПП"
    cover(doc, key)
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    p._p.append(field)
    source = (ROOT/"coursework" if kr else ROOT/"labs"/key) / "report.md"
    add_body(doc, source)
    doc.save(ROOT/"reports"/("coursework.docx" if kr else f"lab-{key}.docx"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", nargs="*", metavar="WORK")
    args = parser.parse_args()
    for key in args.work or TITLES:
        build(key)
