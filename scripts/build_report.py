"""Build the course-design report as a Word document.

Usage:
    python scripts/build_report.py
    python scripts/build_report.py --student-id 202020202 --student-name 张三 --github https://...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import basic_stats, load_secom


RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
REPORT_DIR.mkdir(exist_ok=True)


def set_run_font(
    run,
    *,
    size: float = 10,
    bold: bool = False,
    east: str = "宋体",
    ascii_font: str = "Times New Roman",
    color: str | None = None,
    italic: bool = False,
):
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)


def shade_paragraph(paragraph, fill: str):
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def add_bottom_border(paragraph, color: str = "BFC9D9"):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    ppr.append(pbdr)


def add_field(paragraph, instruction: str, size: float = 8):
    run = paragraph.add_run()
    set_run_font(run, size=size, color="7F7F7F")
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(separate)
    run._r.append(text)
    run._r.append(end)


def set_cell_shading(cell, fill: str):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def set_table_borders(table, color: str = "BFC9D9"):
    tblpr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)
        borders.append(element)
    tblpr.append(borders)


class Report:
    def __init__(self, student_id: str, student_name: str, github: str):
        self.student_id = student_id or "__________"
        self.student_name = student_name or "__________"
        self.github = github or "（GitHub 链接待填写）"
        self.doc = Document()
        self._setup_page()
        self._setup_styles()
        self._setup_header_footer()
        self._load_results()

    def _setup_page(self):
        section = self.doc.sections[0]
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(1.65)
        section.bottom_margin = Cm(1.55)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)
        section.header_distance = Cm(0.8)
        section.footer_distance = Cm(0.75)

    def _setup_styles(self):
        normal = self.doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(10)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        normal.paragraph_format.line_spacing = 1.05
        normal.paragraph_format.space_after = Pt(1)
        normal.paragraph_format.space_before = Pt(0)
        normal.paragraph_format.first_line_indent = Pt(20)
        normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def _setup_header_footer(self):
        section = self.doc.sections[0]
        header = section.header
        paragraph = header.paragraphs[0]
        paragraph.paragraph_format.tab_stops.add_tab_stop(
            Cm(17.0), WD_TAB_ALIGNMENT.RIGHT
        )
        run = paragraph.add_run("深度学习课程设计（2026 秋季）")
        set_run_font(run, size=7.5, color="7F7F7F")
        run = paragraph.add_run("\t基于代价敏感机器学习的半导体制造良率预测")
        set_run_font(run, size=7.5, color="7F7F7F")
        add_bottom_border(paragraph)

        footer = section.footer
        paragraph = footer.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run("第 ")
        set_run_font(run, size=8, color="7F7F7F")
        add_field(paragraph, "PAGE")
        run = paragraph.add_run(" 页")
        set_run_font(run, size=8, color="7F7F7F")

    def _load_results(self):
        self.cv_summary = pd.read_csv(RESULTS / "cv_summary.csv").set_index("model")
        self.temporal = pd.read_csv(RESULTS / "temporal_metrics.csv").set_index("model")
        self.ablation = pd.read_csv(RESULTS / "ablation.csv")
        self.shap = pd.read_csv(RESULTS / "shap_importance.csv")
        self.features, self.y, self.timestamps = load_secom()
        self.stats = basic_stats(self.features, self.y, self.timestamps)

    @staticmethod
    def pm(value: float, std: float | None = None, digits: int = 3) -> str:
        if std is None:
            return f"{value:.{digits}f}"
        return f"{value:.{digits}f}±{std:.{digits}f}"

    def body(self, text: str, *, indent: bool = True, size: float = 10, space_after: float = 1.5):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(size * 2) if indent else Pt(0)
        paragraph.paragraph_format.space_after = Pt(space_after)
        paragraph.paragraph_format.line_spacing = 1.05
        run = paragraph.add_run(text)
        set_run_font(run, size=size)
        return paragraph

    def heading(self, text: str, level: int = 1):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.space_before = Pt(8 if level == 1 else 5)
        paragraph.paragraph_format.space_after = Pt(3 if level == 1 else 2)
        paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run(text)
        set_run_font(
            run,
            size=12 if level == 1 else 10.5,
            bold=True,
            east="微软雅黑",
            color="1F3864" if level == 1 else "2E5496",
        )
        return paragraph

    def caption(self, text: str, *, above: bool = False):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(4 if above else 0)
        paragraph.paragraph_format.space_after = Pt(2 if above else 4)
        paragraph.paragraph_format.keep_with_next = above
        run = paragraph.add_run(text)
        set_run_font(run, size=8.5, color="333333", bold=above)
        return paragraph

    def table(self, headers, rows, widths, *, font_size=8.3, first_left=True):
        table = self.doc.add_table(rows=1, cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        table.allow_autofit = False
        set_table_borders(table)
        header_cells = table.rows[0].cells
        for index, (cell, header) in enumerate(zip(header_cells, headers)):
            cell.text = ""
            cell.width = Cm(widths[index])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, "E8EEF6")
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            run = paragraph.add_run(header)
            set_run_font(run, size=font_size, bold=True, east="微软雅黑")
        for row in rows:
            cells = table.add_row().cells
            for index, (cell, value) in enumerate(zip(cells, row)):
                cell.text = ""
                cell.width = Cm(widths[index])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.first_line_indent = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if index == 0 and first_left else WD_ALIGN_PARAGRAPH.CENTER
                )
                run = paragraph.add_run(str(value))
                set_run_font(run, size=font_size)
        # Repeat the header row if the table crosses a page break.
        trpr = table.rows[0]._tr.get_or_add_trPr()
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        trpr.append(tbl_header)
        return table

    def figure(self, path: Path, width_cm: float, caption: str):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(3)
        paragraph.paragraph_format.space_after = Pt(1)
        paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run()
        run.add_picture(str(path), width=Cm(width_cm))
        self.caption(caption)

    def build(self, output: Path):
        cv = self.cv_summary
        temporal = self.temporal
        shap_top = self.shap.head(5)
        test_period = (
            f"{self.timestamps.iloc[int(len(self.y) * 0.8)]:%Y-%m-%d} 至 "
            f"{self.timestamps.iloc[-1]:%Y-%m-%d}"
        )

        # Title block -----------------------------------------------------
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(4)
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run("深度学习课程设计（2026 秋季）")
        set_run_font(run, size=10, color="666666", east="微软雅黑")

        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(8)
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run("基于代价敏感机器学习的半导体制造良率预测")
        set_run_font(run, size=18, bold=True, east="微软雅黑", color="1F3864")

        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(7)
        run = paragraph.add_run("——基于 UCI SECOM 数据集的实证研究")
        set_run_font(run, size=11, color="444444", east="微软雅黑")

        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(1)
        run = paragraph.add_run(
            f"学号：{self.student_id}　　姓名：{self.student_name}　　2026 年 12 月"
        )
        set_run_font(run, size=9)
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(8)
        run = paragraph.add_run(f"代码与实验记录：{self.github}")
        set_run_font(run, size=9, color="2E5496")

        # Abstract --------------------------------------------------------
        rf = cv.loc["RF"]
        abstract = (
            "半导体制造良率预测通常面临高维、小样本和严重类别不平衡。本文基于 UCI SECOM "
            "数据集（1567 片晶圆、590 个在线传感器特征、104 个失效样本），构建了防信息泄漏的"
            "预处理与评估流程，比较逻辑回归、随机森林、XGBoost、多层感知机（MLP）和 1D-CNN "
            "五种模型，并考察特征选择、类别权重、SMOTE 与缺失指示变量的影响。5×5 重复分层"
            f"交叉验证中，随机森林取得最佳平均精度 AP={rf['ap_mean']:.3f}±{rf['ap_std']:.3f}"
            f"（约为 {self.stats['fail_rate']:.2%} 随机基线的 {rf['ap_lift']:.2f} 倍），"
            f"ROC-AUC={rf['auc_mean']:.3f}±{rf['auc_std']:.3f}；在只复查前 10% 高风险晶圆的"
            f"假设下，可召回 {rf['recall_at_10pct_mean']:.1%} 的失效样本。消融显示类别加权有效，"
            "但特征选择、SMOTE 和缺失指示变量的收益有限。按时间顺序划分训练/测试集后，所有模型"
            f"性能明显下降，随机森林 AP 从 {rf['ap_mean']:.3f} 降至 {temporal.loc['RF', 'ap']:.3f}，"
            "说明随机交叉验证可能高估实际部署效果。SHAP 分析识别出 F059、F033、F460 等主要贡献"
            "特征。结果表明，树集成模型可作为该数据上的有效基线，但面向真实产线仍需关注时间漂移"
            "与外部验证。"
        )
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.left_indent = Cm(0.25)
        paragraph.paragraph_format.right_indent = Cm(0.25)
        paragraph.paragraph_format.space_before = Pt(2)
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run("摘要：")
        set_run_font(run, size=9.3, bold=True, east="微软雅黑")
        run = paragraph.add_run(abstract)
        set_run_font(run, size=9.3)
        shade_paragraph(paragraph, "F5F7FA")

        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(4)
        run = paragraph.add_run("关键词：")
        set_run_font(run, size=9.3, bold=True, east="微软雅黑")
        run = paragraph.add_run("半导体良率预测；类别不平衡；随机森林；多层感知机；SHAP")
        set_run_font(run, size=9.3)

        # 1 -----------------------------------------------------------------
        self.heading("1　研究问题")
        self.body(
            "半导体制造是一个多工序、强耦合的过程。晶圆在制造过程中会产生大量在线传感器测量；"
            "最终测试或电性测试给出失效标签通常滞后，而返工与报废成本很高。若能在最终测试前"
            "根据在线数据识别高风险晶圆，就可以把有限的检测和工程分析资源集中在这些晶圆上，"
            "缩短异常反馈周期。"
        )
        self.body(
            "SECOM 是半导体制造良率预测中常用的公开数据集：1567 片晶圆、590 个匿名化特征，"
            "其中只有 104 片失效（6.64%）。它同时具备三个典型困难：特征数远大于样本数、类别"
            "极不平衡、特征语义被匿名化。这使它适合作为一个小型研究问题的载体。"
        )
        self.body(
            "近年来，人工智能已被广泛用于晶圆良率预测、缺陷分类和工艺异常诊断[7]。公开数据"
            "上的结果虽多，但不同工作的预处理、划分方式和指标并不统一，很多报告只给出准确率"
            "或随机交叉验证结果。本文希望在一个统一、可复现的协议下重新审视几个常见问题。"
        )
        self.body(
            "本文关心四个问题：（1）在线传感器数据是否包含可用于区分失效晶圆的信号？"
            "（2）在统一预处理下，线性模型、树集成模型和深度模型谁更适合这个小样本高维任务？"
            "（3）特征选择、类别权重、SMOTE 等常见手段是否真的带来稳定收益？"
            "（4）随机交叉验证得到的性能能否外推到未来时间段？"
        )
        self.body(
            "研究价值有两方面。工程上，给出一个可复现的良率预警基线，并量化有限复查预算下的"
            "召回能力；方法上，通过时间外推和消融实验说明高维不平衡工业数据的评估陷阱，提醒"
            "不要只看随机交叉验证的准确率或 AUC。本文不提出新算法，重点是把问题、数据、方法和"
            "结论说清楚。"
        )

        # 2 -----------------------------------------------------------------
        self.heading("2　数据与实验环境")
        self.body(
            "数据来自 UCI Machine Learning Repository 的 SECOM 数据集[1]，由 McCann 和 Johnston "
            "于 2008 年捐赠。每行对应一片晶圆，每列对应一个匿名化在线传感器测量；标签 -1 表示"
            "正常、1 表示失效，本文转换为 0/1。数据按生产时间排列，时间跨度为 2008-07-19 至"
            "2008-10-17。表 1 汇总了数据概况。"
        )
        self.caption("表 1　SECOM 数据集概况", above=True)
        self.table(
            ["项目", "数值"],
            [
                ["晶圆样本数", f"{self.stats['n_samples']}"],
                ["传感器特征数", f"{self.stats['n_features']}"],
                ["失效 / 正常样本", f"{self.stats['n_fail']} / {self.stats['n_pass']}"],
                ["失效比例", f"{self.stats['fail_rate']:.2%}"],
                ["缺失单元格比例", f"{self.stats['missing_rate']:.2%}"],
                ["取值恒定列数", f"{self.stats['constant_columns']}"],
                ["缺失超过 50% 的列数", f"{self.stats['columns_missing_gt_50pct']}"],
                ["时间范围", "2008-07-19 至 2008-10-17"],
            ],
            widths=[6.0, 8.0],
        )
        self.body(
            "缺失值占全部单元格的 4.54%，但每一行至少有一个缺失值；116 列在所有样本上取值恒定，"
            "28 列缺失超过 50%。这些统计只在训练折内计算，以免泄漏。由于特征被匿名化，本文无法"
            "把某个特征映射到具体工艺步骤或传感器，只能报告其编号；这也是结果解释的边界。"
        )
        self.body(
            "实验环境为 Windows 11、AMD Ryzen 7 6800H（8 核 16 线程）、16 GB 内存，纯 CPU。"
            "Python 3.12；scikit-learn 1.10.0、XGBoost 3.4.1、PyTorch 2.15.0、SHAP 0.54.1、"
            "imbalanced-learn 0.14.2。所有实验固定随机种子 2026。"
        )

        # 3 -----------------------------------------------------------------
        self.heading("3　方法与技术")
        self.heading("3.1　问题定义与评价指标", level=2)
        self.body(
            "把每片晶圆表示为 x ∈ R^590，标签 y ∈ {0,1}，学习打分函数 s(x)。由于正类仅占 6.64%，"
            "准确率会被多数类主导，因此以 AP（PR 曲线下面积）为主要指标，辅以 ROC-AUC；同时报告"
            "在只复查得分最高的 10% 晶圆时的精确率和召回率（P@10%、R@10%）。AP 的随机基线等于"
            "正类比例 0.066；P@10% 的随机基线也约为 0.066。"
        )
        self.body(
            "误报和漏报的代价并不对称：漏掉失效晶圆可能导致报废或客户退货，误报只增加检测工作量。"
            "因此工程上更关心高召回下的精确率，以及不同报警预算下的收益。"
        )
        self.heading("3.2　预处理与特征选择", level=2)
        self.body(
            "所有预处理都放在 Pipeline 中，只在训练折上拟合：先用中位数填补缺失值并增加缺失指示"
            "变量，再用 RobustScaler 按中位数和四分位距标准化，最后用 F 检验选择 Top-k 特征。"
            "这样既处理了 590 维特征中的大量冗余，也避免了用测试折的标签或分布做特征选择。"
            "树模型对单调缩放不敏感，但统一流程便于比较。"
        )
        self.body(
            "主实验中，线性和树模型取 k=100，深度模型取 k=50：后者参数量更大，需要更强的正则化。"
            "消融实验进一步比较 k=50/100/150/200/全部特征，以及类别权重、SMOTE 和缺失指示变量的"
            "影响。k=100 是预实验阶段固定的，没有根据主表结果反复调整。"
        )
        self.heading("3.3　模型选择", level=2)
        self.body(
            "选择五类归纳偏置不同的模型。逻辑回归（LR）是线性基线，L2 正则，类别权重 balanced，"
            "C=0.05。随机森林（RF）[2]用 800 棵树、min_samples_leaf=2、max_features=sqrt，"
            "类别权重 balanced_subsample。XGBoost[3]是梯度提升树[6]的一种高效实现，用 300 棵树、深度 3、学习率 0.05、行/列采样"
            "0.8/0.5，scale_pos_weight=14。MLP 为 128-64 两层隐藏层，带 BatchNorm、ReLU 和 "
            "dropout 0.3，使用带正类权重的 BCE 损失、AdamW 和早停。1D-CNN 把 Top-50 特征按"
            "训练折 F 分数排序后视为一维序列，经过三层卷积、批归一化、最大池化和全局平均池化"
            "后输出单个 logit，同样使用早停。"
        )
        self.body(
            "树集成适合中小规模表格数据，且对特征缩放和异常值不敏感；深度模型可以学习非线性"
            "表示，但需要更多数据。1D-CNN 的引入带有探索性质：它检验“特征局部交互”是否有用，"
            "但匿名化特征本身没有空间顺序，因此这一假设未必成立。"
        )
        self.heading("3.4　评估流程", level=2)
        self.body(
            "主实验采用 5×5 重复分层交叉验证：每折重新拟合插补、标准化、特征选择和模型，共 25 个"
            "外层折；报告 25 折指标的均值与标准差。所有模型保存逐折预测概率，用于绘制 PR 曲线。"
            "为检验时间外推能力，再按生产顺序取前 80% 训练、后 20% 测试；阈值只在内层 3 折交叉"
            "验证得到的训练集 OOF 预测上选择（最大化 F1），然后固定用于未来测试块。SHAP 和置换"
            "重要性也在该留出测试集上计算。整体流程与防泄漏约束如图 1。"
        )
        self.figure(FIGURES / "fig1_pipeline.png", 15.6, "图 1　研究流程与防泄漏评估设计")

        # 4 -----------------------------------------------------------------
        self.heading("4　设计与实现")
        self.body(
            "代码按数据、模型、评估和脚本四层组织：src/data.py 负责读取与描述统计，src/models.py "
            "定义预处理、五种模型和 PyTorch 封装，src/evaluation.py 实现指标、重复交叉验证与阈值"
            "选择；scripts/ 下的四个脚本分别运行主实验、消融、时间外推和解释分析。所有模型都遵循"
            "scikit-learn 的 fit/predict_proba 接口，因此可以放入同一个 Pipeline 和交叉验证框架。"
        )
        self.body(
            "实现上有三个细节值得说明。第一，PyTorch 模型先在内层 20% 验证集上按 AP 早停，再用"
            "最佳轮数在整个训练折上重训，避免深度模型因少用 20% 训练数据而吃亏。第二，正类权重"
            "在 LR/RF 中用 class_weight、在 XGBoost 中用 scale_pos_weight、在深度模型中用"
            "BCEWithLogitsLoss 的 pos_weight 实现，三种机制对应“代价敏感学习”的不同实现方式。"
            "第三，所有实验输出 CSV/PNG/NPZ，随机种子固定，运行命令与结果文件写入 README。"
            "主实验 125 次拟合在纯 CPU 上约 6 分钟，消融约 5 分钟，时间外推约 1 分钟。"
        )
        self.body("完整代码与实验记录已整理为独立仓库；仓库地址与复现命令见首页。")

        # 5 -----------------------------------------------------------------
        self.heading("5　实验与结果")
        self.heading("5.1　数据概况与主结果", level=2)
        self.body(
            "图 2(a) 显示类别极不平衡；图 2(b) 按周统计失效率，失效率在 1.1%–23.1% 之间波动，"
            "首尾部分周样本量较小（首周 13 片、末周 94 片），中间若干周也存在明显差异。"
            "这说明数据并非平稳分布，为后续时间外推实验提供了动机。"
        )
        self.figure(
            FIGURES / "fig2_data_overview.png",
            15.6,
            "图 2　数据概况：(a) 类别分布；(b) 按周统计的晶圆数与失效率",
        )
        self.body(
            f"表 2 给出 5×5 重复分层交叉验证结果。随机森林取得最佳 AP="
            f"{self.pm(cv.loc['RF','ap_mean'], cv.loc['RF','ap_std'])}，"
            f"ROC-AUC={self.pm(cv.loc['RF','auc_mean'], cv.loc['RF','auc_std'])}；"
            f"在 10% 报警预算下，P@10%={cv.loc['RF','precision_at_10pct_mean']:.3f}、"
            f"R@10%={cv.loc['RF','recall_at_10pct_mean']:.3f}。其 AP 约为随机基线的"
            f" {cv.loc['RF','ap_lift']:.2f} 倍。LR、XGBoost、MLP 和 1D-CNN 的 AP 分别为"
            f" {cv.loc['LR','ap_mean']:.3f}、{cv.loc['XGBoost','ap_mean']:.3f}、"
            f"{cv.loc['MLP','ap_mean']:.3f} 和 {cv.loc['1D-CNN','ap_mean']:.3f}。"
        )
        self.caption("表 2　5×5 重复分层交叉验证结果（25 折，均值±标准差）", above=True)
        rows = []
        for model in ["LR", "RF", "XGBoost", "MLP", "1D-CNN"]:
            row = cv.loc[model]
            rows.append(
                [
                    model,
                    self.pm(row["ap_mean"], row["ap_std"]),
                    self.pm(row["auc_mean"], row["auc_std"]),
                    self.pm(row["precision_at_10pct_mean"], row["precision_at_10pct_std"]),
                    self.pm(row["recall_at_10pct_mean"], row["recall_at_10pct_std"]),
                ]
            )
        self.table(
            ["模型", "AP", "ROC-AUC", "P@10%", "R@10%"],
            rows,
            widths=[3.4, 3.0, 3.0, 3.1, 3.1],
        )
        self.body(
            "从表 2 和图 3 可以看到，RF 的 AP 最高，但与 LR 的差距只有约 0.019，按 25 个外层折做"
            "配对 t 检验的 p≈0.051，尚不足以断言 RF 显著优于 LR；RF 相对 XGBoost、MLP 和 1D-CNN "
            "的优势更明显（p<0.001，仅作描述性参考）。深度模型没有超过树集成：MLP 和 1D-CNN 的"
            " AP 分别为 0.153 和 0.140，但都高于随机基线，说明数据中确实存在可学习信号。可能原因"
            "包括：失效样本仅 104 个，深度模型容易过拟合；匿名化表格特征缺少适合卷积的局部结构；"
            "以及交叉验证折间方差本身较大。"
        )
        self.figure(
            FIGURES / "fig3_model_comparison.png",
            15.8,
            "图 3　主实验结果：(a) 5 次重复的平均 PR 曲线；(b) 25 折 AP 均值与标准差",
        )
        self.body(
            "在报警预算视角下，若每折只复查得分最高的 10% 晶圆，RF 的精确率为 0.185、召回率为"
            " 0.285：也就是说，被复查晶圆中约 18.5% 是真正的失效（随机约 6.6%），能覆盖约 28.5%"
            " 的失效样本。这比随机排序有明显提升，但距离“高置信度拦截”仍有距离，更适合做辅助"
            "筛查而非自动报废决策。"
        )
        self.heading("5.2　消融实验", level=2)
        self.body(
            "表 3 以 RF 为对象，用 5×3 重复分层交叉验证比较特征数、类别不平衡策略和缺失指示变量。"
            "类别加权把 AP 从 0.163 提高到 0.184（AUC 从 0.719 提高到 0.736），说明代价敏感学习"
            "确实有效；SMOTE[4]的 AP 为 0.181，与类别加权接近，没有额外收益，合成样本可能模糊了"
            "局部工艺状态。特征数的影响不单调：k=50 为 0.199，k=100 为 0.184，k=150 为 0.218，"
            "k=200 为 0.209，全部特征为 0.215；差异与折间标准差（约 0.04–0.07）相当，不能得出"
            "“特征选择稳定提升”的结论，RF 自身的随机特征子采样已能处理部分冗余。去掉缺失指示"
            "变量后 AP 为 0.213，略高于保留时的 0.184，提示缺失模式未必携带稳定信号，指示变量"
            "可能增加噪声。需要说明的是，消融使用 5×3 而不是主表的 5×5，因此绝对数值与表 2 不完全"
            "相同；这些比较更适合看相对趋势。"
        )
        self.caption("表 3　随机森林消融实验（5×3 重复分层交叉验证）", above=True)
        rows = []
        for _, row in self.ablation.iterrows():
            rows.append(
                [
                    row["configuration"],
                    self.pm(row["ap_mean"], row["ap_std"]),
                    self.pm(row["auc_mean"], row["auc_std"]),
                    f"{row['recall_at_10pct']:.3f}",
                ]
            )
        self.table(["配置", "AP", "ROC-AUC", "R@10%"], rows, widths=[8.2, 3.2, 3.0, 2.6])
        self.heading("5.3　时间外推与模型稳定性", level=2)
        self.body(
            f"按时间顺序取前 80% 训练、后 20% 测试（测试期 {test_period}，314 片、17 片失效），"
            "结果见表 4 和图 4(b)。所有模型的 AP 都明显下降：RF 从 0.181 降至 0.070，AUC 从"
            " 0.728 降至 0.581；LR 从 0.162 降至 0.132，XGBoost 从 0.153 降至 0.109，MLP 从"
            " 0.153 降至 0.102，1D-CNN 从 0.140 降至 0.130。RF 在随机 CV 中最好，但在时间外推中"
            "几乎退化为随机水平（测试集正类比例 5.41%，AP 0.070）；它的内层阈值 0.152 在测试集上"
            "没有产生真正阳性，F1 为 0。LR 的绝对性能不高，却是时间外推下相对稳定的一种。"
        )
        self.caption("表 4　时间外推结果（前 80% 训练、后 20% 测试）", above=True)
        rows = []
        for model in ["LR", "RF", "XGBoost", "MLP", "1D-CNN"]:
            row = temporal.loc[model]
            rows.append(
                [
                    model,
                    f"{row['ap']:.3f}",
                    f"{row['auc']:.3f}",
                    f"{row['threshold']:.3f}",
                    f"{row['f1']:.3f}",
                    f"{row['precision']:.3f}",
                    f"{row['recall']:.3f}",
                ]
            )
        self.table(
            ["模型", "AP", "ROC-AUC", "阈值", "F1", "Precision", "Recall"],
            rows,
            widths=[2.6, 2.1, 2.3, 2.0, 2.0, 2.4, 2.2],
        )
        self.body(
            "测试集只有 17 个失效样本，单次时间划分的估计不确定性较大。我们补充了 RF 的滚动原点"
            "验证：4 个时间块的测试 AP 分别为 0.075、0.111、0.050、0.076，AUC 在 0.44–0.71 之间，"
            "结论与单次划分一致——随机 CV 的高 AP 不能直接外推到未来。可能原因包括工艺漂移、"
            "失效模式变化、相邻晶圆之间的时间相关性使随机折产生乐观偏差，以及阈值在小样本上的"
            "不稳定。这一结果比“RF 比 LR 高 0.019”更重要：它说明在工业时间序列数据上，随机划分"
            "只能回答“数据中是否有信号”，不能回答“明天能否用”。"
        )
        self.heading("5.4　特征归因", level=2)
        self.body(
            "在时间留出集上，对 RF 计算 SHAP[5] 值（图 4(a)）。平均 |SHAP| 最大的特征是 F059"
            f"（{shap_top.iloc[0]['mean_abs_shap']:.4f}），其后依次为 F033、F460、F103、F000。"
            "置换重要性的前五名为 F033、F348、F129、F510、F103，与 SHAP 结果有部分重叠（F033、"
            "F510、F103、F125、F079、F431 等）。这说明模型主要依赖少数几个传感器，且不同归因"
            "方法对“谁是第一”并不完全一致。由于特征匿名化，我们只能说这些编号值得工艺工程师"
            "优先核对，不能据此声称具体工艺原因；SHAP 解释的是模型行为，不是因果效应。"
        )
        self.figure(
            FIGURES / "fig4_interpretation.png",
            15.8,
            "图 4　(a) RF 的 SHAP Top-15 特征；(b) 随机 CV 与时间外推 AP 对比",
        )

        # 6 -----------------------------------------------------------------
        self.heading("6　分析与思考")
        self.body(
            "本文的主要优点是把“防止信息泄漏”落实到流程里：插补、标准化、特征选择都在训练折内"
            "拟合，主结果用 5×5 重复分层交叉验证，额外做时间外推，并在留出集上计算解释性结果。"
            "同时，实验覆盖了线性、bagging、boosting、全连接深度和卷积深度五类模型，指标既包括"
            "阈值无关的 AP/AUC，也包括面向有限复查预算的 P@10%/R@10%，比单看准确率更贴近良率"
            "预警的实际决策。"
        )
        self.body(
            "不足也很明显。第一，数据只有 1567 片晶圆和 104 个失效样本，25 折指标的方差较大，"
            "模型间的小差异很难可靠区分；第二，只有单个数据集、单个时间段，缺少跨产线、跨批次"
            "的外部验证；第三，特征被匿名化，无法结合工艺知识构造更有物理意义的特征，也无法把"
            "SHAP 结果转化为可执行的工艺参数调整；第四，误报/漏报成本没有被显式量化，阈值只是"
            "在训练集上最大化 F1，未必符合真实成本结构；第五，深度模型只做了有限调参，1D-CNN "
            "的特征排序假设本身并不充分。"
        )
        self.body(
            "可能的改进方向包括：收集更多批次和更多失效样本，做跨时间段、跨机台的验证；采用"
            "滚动原点或时间序列交叉验证，并加入漂移检测与定期重训；用明确的成本矩阵选择阈值，"
            "并做概率校准；结合传感器元数据和工艺知识做特征工程；尝试对时间序列建模的序列模型"
            "或迁移学习；以及用嵌套交叉验证同时选择特征数和超参数，减少评估偏差。"
        )
        self.body(
            "从更广的角度看，AI 在集成电路工程中的价值不只在于提升一个点的 AUC，而在于把数据、"
            "工艺知识和评价指标对齐。SECOM 的特征匿名化使模型只能做统计关联，无法给出物理机制；"
            "真正落地需要工艺工程师参与特征构造、结果复核和在线监控。本文的结果也提示，课堂"
            "作业中“随机 CV 很高”未必等于“工程上可用”，时间外推和代价分析应当成为默认步骤。"
        )

        # 7 -----------------------------------------------------------------
        self.heading("7　结论")
        self.body(
            f"在 SECOM 数据集上，经过折内预处理和类别加权的随机森林在 5×5 重复分层交叉验证中"
            f"取得 AP={cv.loc['RF','ap_mean']:.3f}、ROC-AUC={cv.loc['RF','auc_mean']:.3f}，"
            f"AP 约为随机基线的 {cv.loc['RF','ap_lift']:.2f} 倍；在 10% 报警预算下可召回约"
            f" {cv.loc['RF','recall_at_10pct_mean']:.1%} 的失效晶圆。深度模型没有超过树集成，"
            "说明在小样本、匿名化表格特征上，经过恰当预处理的树模型仍是强基线。类别加权有效，"
            "特征选择、SMOTE 和缺失指示变量的收益不稳定。时间外推使所有模型性能下降，RF 的 AP"
            "降至 0.070，提示随机交叉验证会高估部署效果。面向真实产线，应优先补齐时间外推、"
            "成本敏感阈值和外部验证，而不是继续追求随机 CV 上的小数点提升。"
        )

        # References --------------------------------------------------------
        self.heading("参考文献")
        references = [
            "[1] McCann M, Johnston A. SECOM [Dataset]. UCI Machine Learning Repository, 2008. "
            "https://doi.org/10.24432/C54305.",
            "[2] Breiman L. Random Forests. Machine Learning, 2001, 45(1): 5-32. "
            "https://doi.org/10.1023/A:1010933404324.",
            "[3] Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. KDD 2016: "
            "785-794. https://doi.org/10.1145/2939672.2939785.",
            "[4] Chawla N V, Bowyer K W, Hall L O, et al. SMOTE: Synthetic Minority "
            "Over-sampling Technique. Journal of Artificial Intelligence Research, 2002, "
            "16: 321-357. https://doi.org/10.1613/jair.953.",
            "[5] Lundberg S M, Lee S I. A Unified Approach to Interpreting Model Predictions. "
            "Advances in Neural Information Processing Systems, 2017, 30: 4765-4774.",
            "[6] Friedman J H. Greedy Function Approximation: A Gradient Boosting Machine. "
            "The Annals of Statistics, 2001, 29(5): 1189-1232.",
            "[7] Zhao D, Chen Y, Guo P, et al. A Survey on Semiconductor Wafer Yield "
            "Prediction by Artificial Intelligence. Microelectronics Journal, 2026, 167: "
            "106958. https://doi.org/10.1016/j.mejo.2025.106958.",
        ]
        for reference in references:
            paragraph = self.doc.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Pt(0)
            paragraph.paragraph_format.left_indent = Cm(0.55)
            paragraph.paragraph_format.first_line_indent = Cm(-0.55)
            paragraph.paragraph_format.space_after = Pt(1)
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(reference)
            set_run_font(run, size=8.5)

        self.doc.save(output)
        print(f"Report written to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-id", default="")
    parser.add_argument("--student-name", default="")
    parser.add_argument("--github", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    report = Report(args.student_id, args.student_name, args.github)
    if args.output:
        output = Path(args.output)
    else:
        if args.student_id and args.student_name:
            output = REPORT_DIR / f"{args.student_id}-{args.student_name}.docx"
        else:
            output = REPORT_DIR / "ic-yield-ai-report.docx"
    report.build(output)


if __name__ == "__main__":
    main()
