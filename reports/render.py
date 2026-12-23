"""Render one set of report sections to native Word and LaTeX tables."""

import shutil
import subprocess
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT

NAVY = "193A55"
TEAL = "006F70"
STEM = "TriBioNode_Unified_Report"


def tex(s):
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
        "²": r"\textsuperscript{2}",
        "−": r"\ensuremath{-}",
        "×": r"\ensuremath{\times}",
        "•": r"\textbullet{}",
    }
    return "".join(replacements.get(c, c) for c in str(s))


def element(name, **attrs):
    node = OxmlElement("w:" + name)
    for key, val in attrs.items():
        node.set(qn("w:" + key), str(val))
    return node


def font(run, size, color="000000", bold=False, name="Times New Roman"):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.bold = bold


PREAMBLE = r"""\documentclass[12pt,letterpaper]{article}
\usepackage[T1]{fontenc}
\usepackage{tgtermes,graphicx,array,fancyhdr,fix-cm}
\usepackage[table]{xcolor}
\usepackage[margin=1in,headheight=16pt]{geometry}
\usepackage[hidelinks,pdftitle={TriBioNode unified model}]{hyperref}
\definecolor{navy}{HTML}{193A55}
\definecolor{teal}{HTML}{006F70}
\definecolor{pale}{HTML}{EFF5F8}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\color{navy}\textbf{TriBioNode}}
\fancyhead[R]{\small\color{navy}Molecular property prediction}
\fancyfoot[L]{\small\color{navy}Unified model\quad / \quad Technical report}
\fancyfoot[R]{\small\color{navy}\thepage}
\renewcommand{\headrulewidth}{0pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\raggedright
\newcommand{\heading}[1]{\par\vspace{3pt}{\fontsize{14}{16}\selectfont\bfseries\color{navy}#1\par}}
\begin{document}
"""


class Report:
    def __init__(self, root):
        self.root = root
        self.out = root / "reports"
        self.latex = root / "latex"
        self.latex.mkdir(exist_ok=True)
        self.word = Document()
        self.word.core_properties.title = "TriBioNode unified model"
        self.word.core_properties.author = "TriBioNode project"
        self.source = [PREAMBLE]
        self.num = 0
        sec = self.word.sections[0]
        sec.page_height, sec.page_width = Inches(11), Inches(8.5)
        sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = (
            Inches(1)
        )
        for key, size in (
            ("Normal", 12),
            ("Title", 18),
            ("Heading 1", 17),
            ("Heading 2", 14),
        ):
            style = self.word.styles[key]
            font(style, size, bold=key != "Normal")
            fmt = style.paragraph_format
            fmt.line_spacing = 1.1
            fmt.space_before = Pt(4 if key == "Heading 2" else 0)
            fmt.space_after = Pt(6)
            for border in style.element.xpath("./w:pPr/w:pBdr"):
                border.getparent().remove(border)
        for hdr, text in [
            (sec.header, "TriBioNode\tMolecular property prediction"),
            (sec.footer, "Unified model   /   Technical report\t"),
        ]:
            p = hdr.paragraphs[0]
            p.style = "Normal"
            p.paragraph_format.tab_stops.add_tab_stop(
                Inches(6.5), WD_TAB_ALIGNMENT.RIGHT
            )
            font(p.add_run(text), 10, NAVY)
        p._p.append(element("fldSimple", instr="PAGE"))

    def page(self, title, section):
        self.num += 1
        if self.num > 1:
            self.source.append(r"\newpage")
        p = self.word.add_paragraph()
        p.paragraph_format.page_break_before = self.num > 1
        p.paragraph_format.space_after = Pt(3)
        label = f"{self.num:02}   /   {section.upper()}"
        font(p.add_run(label), 10, TEAL, True)
        self.word.add_paragraph(title, style="Title" if self.num == 1 else "Heading 1")
        self.source.extend(
            [
                r"\pdfbookmark[1]{" + tex(title) + "}{section" + str(self.num) + "}",
                r"{\small\bfseries\color{teal}" + tex(label) + r"\par}",
                r"{\fontsize{19}{21}\selectfont\bfseries " + tex(title) + r"\par}",
            ]
        )

    def text(self, text):
        self.word.add_paragraph(text)
        self.source.append(tex(text) + r"\par")

    def heading(self, text):
        self.word.add_heading(text, level=2)
        self.source.append(r"\heading{" + tex(text) + "}")

    def note(self, text):
        p = self.word.add_paragraph()
        font(p.add_run(text), 10.5, NAVY)
        self.source.append(r"{\small\color{navy}" + tex(text) + r"\par}")

    def code(self, text):
        p = self.word.add_paragraph()
        font(p.add_run(text), 9.5, TEAL, False, "Courier New")
        self.source.append(
            r"{\small\ttfamily\color{teal}"
            + r"\\".join(tex(line) for line in text.splitlines())
            + r"\par}"
        )

    def figure(self, name, caption):
        path = self.root / "figures" / (name + ".png")
        p = self.word.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1
        p.paragraph_format.space_after = Pt(3)
        p.add_run().add_picture(str(path), width=Inches(6.35))
        self.source.append(
            r"\includegraphics[width=.98\linewidth]{../figures/" + name + r".png}\par"
        )
        self.note(caption)

    def table(self, name, header, widths, rows, left=1):
        assert abs(sum(widths) - 6.5) < 0.001 and len(header) == len(widths)
        left = range(left) if isinstance(left, int) else left
        tab = self.word.add_table(rows=0, cols=len(widths))
        tab.alignment = WD_TABLE_ALIGNMENT.CENTER
        tab.autofit = False
        edges = element("tblBorders")
        for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
            edges.append(element(side, val="single", sz=4, color="D9D9D9"))
        tab._tbl.tblPr.append(edges)
        margins = element("tblCellMar")
        for side, amount in [("left", 80), ("right", 80), ("top", 34), ("bottom", 34)]:
            margins.append(element(side, w=amount, type="dxa"))
        tab._tbl.tblPr.append(margins)
        cols = []
        for i, width in enumerate(widths):
            tab.columns[i].width = Inches(width)
            align = "raggedright" if i in left else "raggedleft"
            cols.append(
                ">{\\"
                + align
                + r"\arraybackslash}p{\dimexpr "
                + str(width)
                + r"in-2\tabcolsep\relax}"
            )
        lines = [
            r"\begingroup\fontsize{10.5}{12}\selectfont\setlength{\tabcolsep}{4pt}",
            r"\renewcommand{\arraystretch}{1.29}\rowcolors{2}{white}{pale}",
            r"\begin{tabular}{" + "".join(cols) + "}",
        ]
        for j, values in enumerate([header] + rows):
            assert len(values) == len(widths)
            row = tab.add_row()
            prop = row._tr.get_or_add_trPr()
            prop.append(element("cantSplit"))
            if j == 0:
                prop.append(element("tblHeader"))
            for i, cell in enumerate(row.cells):
                cell.width = Inches(widths[i])
                cell._tc.get_or_add_tcPr().append(
                    element(
                        "shd",
                        fill=NAVY if not j else ("EFF5F8" if j % 2 == 0 else "FFFFFF"),
                    )
                )
                p = cell.paragraphs[0]
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if i in left else WD_ALIGN_PARAGRAPH.RIGHT
                )
                pf = p.paragraph_format
                pf.line_spacing = 1
                pf.space_before = pf.space_after = Pt(0)
                pf.keep_with_next = j == 0
                font(
                    p.add_run(str(values[i])),
                    10.5,
                    "FFFFFF" if not j else "000000",
                    j == 0,
                )
            if j == 0:
                lines.append(
                    r"\rowcolor{navy} "
                    + " & ".join(r"\color{white}\bfseries " + tex(x) for x in values)
                    + r"\\"
                )
            else:
                lines.append(" & ".join(tex(x) for x in values) + r"\\")
        lines.append(r"\end{tabular}\par\endgroup")
        (self.latex / (name + ".tex")).write_text("\n".join(lines) + "\n")
        self.source.append(r"\input{" + name + ".tex}")
        p = self.word.add_paragraph()
        p.paragraph_format.line_spacing = Pt(2)
        p.paragraph_format.space_after = Pt(3)

    def save(self):
        self.word.save(self.out / (STEM + ".docx"))
        (self.latex / "main.tex").write_text(
            "\n".join([*self.source, r"\end{document}", ""])
        )
        subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "main.tex",
            ],
            cwd=self.latex,
            check=True,
        )
        shutil.copyfile(self.latex / "main.pdf", self.out / (STEM + ".pdf"))
