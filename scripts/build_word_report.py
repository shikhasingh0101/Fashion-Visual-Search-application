from pathlib import Path
import re

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "integrated_report.md"
OUTPUT = ROOT / "reports" / "Integrated_Project_Report_UPDATED.docx"

def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Page ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)

def add_formatted_text(paragraph, text):
    pattern = re.compile(r'(\*\*.*?\*\*|`.*?`)')
    for part in pattern.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(80, 80, 80)
        else:
            paragraph.add_run(part)

def is_table_row(line):
    return line.strip().startswith("|") and line.strip().endswith("|")

def parse_table(lines, start, document):
    rows = []
    i = start
    while i < len(lines) and is_table_row(lines[i]):
        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            rows.append(cells)
        i += 1

    if not rows:
        return i

    columns = max(len(row) for row in rows)
    table = document.add_table(rows=0, cols=columns)
    table.style = "Light Shading Accent 1"

    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for col_index in range(columns):
            value = values[col_index] if col_index < len(values) else ""
            cell = cells[col_index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            add_formatted_text(paragraph, value)
            for run in paragraph.runs:
                run.font.size = Pt(9)
                if row_index == 0:
                    run.bold = True

    document.add_paragraph()
    return i

def add_eda_charts(document):
    charts = [
        ("EDA chart: Master-category distribution",
         ROOT / "reports" / "eda_master_category.png"),
        ("EDA chart: Base-colour distribution",
         ROOT / "reports" / "eda_base_colours.png"),
    ]
    for caption, path in charts:
        if path.exists():
            p = document.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run(caption).bold = True
            image_p = document.add_paragraph()
            image_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            image_p.add_run().add_picture(str(path), width=Inches(5.8))

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    document = Document()

    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = document.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(10)
    styles["Normal"].paragraph_format.space_after = Pt(6)

    for style_name, size in [
        ("Title", 24), ("Heading 1", 17),
        ("Heading 2", 13), ("Heading 3", 11)
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(31, 78, 121)

    footer = section.footer.paragraphs[0]
    add_page_number(footer)

    i = 0
    chart_inserted = False

    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        if is_table_row(line):
            i = parse_table(lines, i, document)
            continue

        if line.startswith("# "):
            p = document.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_formatted_text(p, line[2:])
        elif line.startswith("### "):
            p = document.add_paragraph(style="Heading 2")
            add_formatted_text(p, line[4:])
        elif line.startswith("## "):
            p = document.add_paragraph(style="Heading 1")
            add_formatted_text(p, line[3:])
        elif line.startswith("- "):
            p = document.add_paragraph(style="List Bullet")
            add_formatted_text(p, line[2:])
        elif re.match(r"^\d+\.\s", line):
            p = document.add_paragraph(style="List Number")
            add_formatted_text(p, re.sub(r"^\d+\.\s", "", line))
        else:
            p = document.add_paragraph()
            add_formatted_text(p, line)

        if (
            not chart_inserted
            and "Detailed counts and charts are provided" in line
        ):
            add_eda_charts(document)
            chart_inserted = True

        i += 1

    document.core_properties.title = "Visual Search Feature Store for Fashion"
    document.core_properties.subject = (
        "Feature Engineering, MLOps and Applied Data Science project report"
    )
    document.core_properties.author = "Shikha Singh"

    document.save(OUTPUT)

    check = Document(OUTPUT)
    full_text = "\n".join(p.text for p in check.paragraphs)
    full_text += "\n" + "\n".join(
        cell.text for table in check.tables
        for row in table.rows for cell in row.cells
    )

    required = [
        "Experiment 3: ResNet50 transfer learning",
        "90.00%",
        "0.8870",
        "2048",
        "Official course-outcome mapping",
    ]
    missing = [item for item in required if item not in full_text]
    if missing:
        raise RuntimeError(f"Verification failed; missing: {missing}")

    print("Word report generated:", OUTPUT)
    print("Paragraphs:", len(check.paragraphs))
    print("Tables:", len(check.tables))
    print("EDA charts inserted:", chart_inserted)
    print("Verified CNN results, shared-query comparison and CO mapping.")

if __name__ == "__main__":
    main()
