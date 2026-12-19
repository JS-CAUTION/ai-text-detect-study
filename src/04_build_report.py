"""
04_build_report.py
读取四组对照实验数据 (data/processed/*.csv & experiment_summary.json) 与 300 DPI 高清图表，
使用 python-docx 自动生成排版规范的《课程分析报告.docx》（保存至 report/ 目录）。
"""
import os
import json
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
FIG_DIR = os.path.join(BASE_DIR, "figures")
REPORT_DIR = os.path.join(BASE_DIR, "report")
os.makedirs(REPORT_DIR, exist_ok=True)


def set_cell_bg(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths=None):
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    try:
        table.style = "Table Grid"
    except KeyError:
        tbl_pr = table._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
            '<w:left w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
            '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
            '<w:right w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
            '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
            '</w:tblBorders>'
        )
        tbl_pr.append(borders)

    # 表头
    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = ""
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)
        run.font.name = "微软雅黑"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        set_cell_bg(hdr_cells[j], "2B5B84")
        set_cell_margins(hdr_cells[j])

    # 数据行
    for i, row_data in enumerate(rows):
        row_cells = table.rows[i + 1].cells
        bg = "F4F7FA" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_data):
            row_cells[j].text = ""
            p = row_cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(val))
            run.font.size = Pt(9.0)
            run.font.name = "宋体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            set_cell_bg(row_cells[j], bg)
            set_cell_margins(row_cells[j])

    if col_widths:
        for row in table.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Inches(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def add_heading(doc: Document, text: str, level: int = 1):
    style_name = f"Heading {level}"
    if style_name in doc.styles:
        h = doc.add_heading(text, level=level)
    else:
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(14 if level == 1 else 10)
        h.paragraph_format.space_after = Pt(6 if level == 1 else 4)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(text)
        r.bold = True
        r.font.size = Pt(14 if level == 1 else 12)
    for run in h.runs:
        run.font.name = "微软雅黑"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        run.font.color.rgb = RGBColor(27, 59, 95) if level <= 2 else RGBColor(45, 75, 110)
    return h


def add_body(doc: Document, text: str, bold_prefix: str = None, indent: bool = True):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(5)
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.28)
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.size = Pt(10.5)
        r_pre.font.name = "宋体"
        r_pre._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    r.font.name = "宋体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    return p


def add_bullet(doc: Document, bold_prefix: str, text: str):
    if "List Bullet" in doc.styles:
        p = doc.add_paragraph(style="List Bullet")
    else:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.first_line_indent = Inches(-0.16)
        rb = p.add_run("• ")
        rb.font.size = Pt(10.2)
        rb.font.name = "宋体"
        rb._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(3)
    r1 = p.add_run(bold_prefix)
    r1.bold = True
    r1.font.size = Pt(10.2)
    r1.font.name = "宋体"
    r1._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    r2 = p.add_run(text)
    r2.font.size = Pt(10.2)
    r2.font.name = "宋体"
    r2._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def add_figure(doc: Document, img_path: str, caption: str, width_in: float = 6.1):
    if not os.path.exists(img_path):
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(img_path, width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.bold = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(70, 70, 70)
    r.font.name = "微软雅黑"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")


def build_report():
    summary = json.load(open(os.path.join(PROC_DIR, "experiment_summary.json"), encoding="utf-8"))
    df_exp1 = pd.read_csv(os.path.join(PROC_DIR, "exp1_baseline_detection.csv"))
    df_exp2 = pd.read_csv(os.path.join(PROC_DIR, "exp2_evasion_comparison.csv"))
    df_exp3 = pd.read_csv(os.path.join(PROC_DIR, "exp3_watermark_evasion.csv"))
    df_exp4 = pd.read_csv(os.path.join(PROC_DIR, "exp4_multimodal_simulation.csv"))

    cover_tpl = os.path.join(REPORT_DIR, "cover_template.docx")
    doc = Document(cover_tpl) if os.path.exists(cover_tpl) else Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.95)

    # ==================== 封面 / 标题区 ====================
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(18)
    p_title.paragraph_format.space_after = Pt(8)
    rt = p_title.add_run("面向中文 AI 写作场景的“去 AI 味”：\n文本 AI 检测、去 AI 特征攻防研究与教师端综合研判")
    rt.bold = True
    rt.font.size = Pt(18)
    rt.font.color.rgb = RGBColor(27, 59, 95)
    rt.font.name = "微软雅黑"
    rt._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(14)
    rs = p_sub.add_run("《开源人工智能》课程研究与攻防验证报告  |  纯中文多文体实证研究")
    rs.font.size = Pt(11)
    rs.font.color.rgb = RGBColor(90, 90, 90)
    rs.font.name = "微软雅黑"
    rs._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

    add_body(
        doc,
        "本研究聚焦大语言模型普及后中文写作场景下的 AI 文本检测与“去 AI 味”攻防对抗问题，严格遵循“仅限技术原理探究与攻防边界验证、严禁用于学术作弊或消除版权水印”的科研伦理准则。"
        "项目自主搭建了涵盖多文体中文对照测试集（N=82）与 KGW 红绿词表水印测试集（N=20）的本地可复现评测流水线，系统评测了三类典型开源检测范式（多尺度正无标签有监督分类器 MPU-RoBERTa zhv3、Fast-DetectGPT 零样本条件概率曲率及 PPL/Burstiness/GLTR 经典统计特征）与 KGW 文本水印在不同写作场景下的误报与漏报缺陷；"
        "进一步设计并实现了具备四档递进策略的“去 AI 味”诊断与辅助润色引擎（S1~S4），其中核心方案 S3/S4 创新引入“前置八股句法骨架破除 + 跨文体少样本人类语体迁移 + 基于未饱和对数几率的逐句/双句闭环靶向精修”。"
        "通过 120 组检测攻防对照与 100 组水印擦除测试，揭示了浅层规则（S1）与纯大模型单次改写（S2）在现代多尺度分类器面前几乎失效，而 S3/S4 闭环改写可将 MPU-RoBERTa (zhv3) 检出率从 100.0% 压降至 58.3%~83.3%（其中【技术科普】S4 降至 0.0%、典型学术摘要可由 99.9%+ 压降至 9.3%~20.0%），同时将 Fast-DetectGPT 检出率压降至 4.2%~8.3%、KGW 水印存活率压降至 35%~45%；"
        "基于上述本地多维实证，最终设计并开源了“文本检测权重封顶 25%”的教师端四维多模态综合研判框架与支持长论文无截断分析的交互式 Web 平台。",
        bold_prefix="摘要：",
        indent=False,
    )

    # ==================== 第1章 ====================
    add_heading(doc, "1. 研究背景与开源文本 AI 检测及水印原理调研", level=1)
    add_body(
        doc,
        "随着通用大语言模型在高校课程作业、学术综述与日常写作中的广泛应用，如何科学甄别机器生成文本（Machine-Generated Text, MGT）并防范滥用，已成为当前教育治理与开源人工智能安全领域的核心议题。"
        "然而，一线教学实践中暴露出两类突出矛盾：一方面，部分高校简单将单一检测器的百分比结果等同于“学术不端证据”，导致大量文风严谨的原创论文被误报“错杀”；另一方面，各类“去 AI 味”改写工具层出不穷，检测器与文本水印在对抗性重述面前的真实鲁棒性边界亟待定量厘清。"
    )
    add_heading(doc, "1.1 三类主流开源文本 AI 检测技术路线", level=2)
    add_bullet(
        doc,
        "（1）有监督多尺度预训练分类器（MPU-RoBERTa zhv3）：",
        "采用面向现代中文大语言模型升级的多尺度正无标签学习（Multiscale Positive-Unlabeled, MPU）有监督分类器（yuchuantian/AIGC_detector_zhv3，基于 chinese-roberta-wwm-ext 微调）。相比早期仅基于 ChatGPT 早期问答语料（HC3-Chinese）微调的 2023 版分类器（在面对 DeepSeek 等新一代大模型论文时易发生跨代严重漏报），MPU 多尺度训练覆盖 DeepSeek、Qwen、GPT-4 等多种现代中文大模型，并显式增强了不同句段长度尺度下的语义分布拟合，但其严格边界也可能在严谨学术规范文体上带来更高误报风险。"
    )
    add_bullet(
        doc,
        "（2）零样本条件概率曲率检测（Fast-DetectGPT 范式）：",
        "利用因果语言模型在自回归采样时倾向选取局部条件概率极高（正曲率）Token 的几何特征，直接基于代理模型单次前向推理计算解析期望与方差，构造标准化曲率统计量 d(x) = Σ_t (log p(x_t|x_<t) - μ_t) / √(Σ_t σ_t²)。相比早期需反复调用掩码模型扰动百次的 DetectGPT，其推理耗时降低两个数量级，但受代理模型与生成模型词表分布差异及阈值标定影响显著。"
    )
    add_bullet(
        doc,
        "（3）经典统计特征检测（Perplexity、Burstiness 与 GLTR）：",
        "困惑度（PPL）衡量文本序列在语言模型下的平均意外程度；突发性（Burstiness）刻画句长与句级困惑度的波动方差；GLTR 统计观测 Token 落入模型预测概率前 10 位（Top-10）的占比。此类方法无需训练即可部署，却隐含着“人类写作必然高困惑、高波动”的强假设。"
    )

    add_heading(doc, "1.2 大模型文本水印原理（KGW 红绿词表算法）", level=2)
    add_body(
        doc,
        "与被动检测不同，Kirchenbauer 等人提出的 KGW 软水印属于主动溯源机制：在自回归生成第 t 个 Token 时，以前序 Token 哈希作为伪随机种子，将整个词表 V 划分为比例为 γ 的“绿名单”与 (1-γ) 的“红名单”，在 Softmax 采样前对绿名单 Token 的 logits 统一施加正偏置 δ（本实验设定 γ=0.25, δ=2.5）。"
        "检测端无需访问原始生成模型参数，仅需利用相同哈希切分统计落入绿名单的 Token 数 |S|_G，并计算单侧标准正态统计量 z = (|S|_G - γT) / √(Tγ(1-γ))。当 z ≥ 4.0（对应理论误报率 p < 3.17×10⁻⁵）时，即可在统计学上确认文本源自带水印的大模型。"
    )

    # ==================== 第2章 ====================
    add_heading(doc, "2. 纯中文多文体基础检测实验与工具缺陷分析", level=1)
    add_heading(doc, "2.1 多文体对照测试集构建与实验设置", level=2)
    add_body(
        doc,
        f"为全面检验检测器在不同中文语域下的真实泛化能力与误报风险，本研究构建了包含 4 类典型文体（学术摘要、课程议论文、新闻时评、技术科普）的中文对照语料库（主测试集 N={summary['corpus_size']} 条，人类与 AI 各 40 条），"
        "其中人类样本源自开源中文人类问答语料 HC3-Chinese 及中文学术规范摘要库，AI 对照样本由本地 RTX 4060 显卡部署的开源大模型 Qwen2.5-7B 围绕完全相同的 40 个题目生成；另专门引入 1925 年朱自清《背影》节选（186 字）与 1922 年《匆匆》节选（435 字）作为前大模型时代经典散文边界对照。"
        "水印基线集则采用 Qwen2.5-0.5B-Instruct 挂载 KGW 水印处理器生成 20 条样本（每类文体 5 条）。"
    )

    bm = summary["baseline_metrics"]
    rows_exp1 = []
    name_map = [
        ("RoBERTa-Chinese", "有监督 MPU-RoBERTa (zhv3)"),
        ("Fast-DetectGPT", "零样本 Fast-DetectGPT 曲率"),
        ("Stat-PPL-GLTR", "经典统计 PPL+Burstiness+GLTR"),
        ("Ensemble", "三类检测器加权融合基线"),
    ]
    for k, cname in name_map:
        m = bm[k]
        rows_exp1.append([
            cname,
            f"{m['auroc']:.4f}",
            f"{m['precision']*100:.1f}%",
            f"{m['recall_tpr']*100:.1f}%",
            f"{m['f1']:.4f}",
            f"{m['fpr']*100:.1f}%",
            f"{m['fnr']*100:.1f}%",
        ])
    add_styled_table(
        doc,
        ["检测器范式", "AUROC", "精确率", "检出率(TPR)", "F1 分数", "误报率(FPR)", "漏报率(FNR)"],
        rows_exp1,
        col_widths=[2.0, 0.7, 0.7, 0.85, 0.7, 0.85, 0.85],
    )
    add_figure(doc, os.path.join(FIG_DIR, "fig1_detector_roc_and_metrics.png"), "图 1  三类开源中文 AI 检测器 ROC 曲线及基础检出/误报/漏报性能对比")

    add_heading(doc, "2.2 现有检测工具三大典型缺陷实证（误报、漏报与短文本脆弱性）", level=2)
    gfp = summary["genre_false_positive"]
    rows_fp = []
    for g in ["学术摘要", "技术科普", "新闻时评", "课程议论文"]:
        v = gfp[g]
        rows_fp.append([
            g,
            f"{v['mean_ppl']:.2f}",
            f"{v['roberta_fpr']*100:.1f}%",
            f"{v['fast_fpr']*100:.1f}%",
            f"{v['stat_fpr']*100:.1f}%",
            f"{v['mean_ensemble_prob']*100:.1f}%",
        ])
    add_styled_table(
        doc,
        ["中文人类文本文体", "人类均值 PPL", "MPU-RoBERTa(zhv3) 误报率", "Fast-DetectGPT 误报率", "统计法误报率", "融合 AI 均值概率"],
        rows_fp,
        col_widths=[1.3, 1.0, 1.15, 1.1, 0.95, 1.1],
    )
    add_figure(doc, os.path.join(FIG_DIR, "fig2_genre_false_positive_analysis.png"), "图 2  人类原创文本在四类中文写作场景下的 AI 置信概率分布与误报率热力图")

    add_bullet(
        doc,
        "缺陷一（多尺度有监督模型在严谨学术摘要与统计法在科普文本中的结构性误报）：",
        f"从表 2 和图 2 可见，新一代有监督分类器 MPU-RoBERTa (zhv3) 虽实现了对全部 AI 样本（及实测 DeepSeek 学术论文）的 100.0% 高检出且在科普/新闻/议论文人类样本上实现 0.0% 误报，但在结构严谨高度规范的【学术摘要】人类样本上出现了 {gfp['学术摘要']['roberta_fpr']*100:.1f}% 的高误报（拉高整体误报率至 {bm['RoBERTa-Chinese']['fpr']*100:.1f}%）；与此同时，PPL+GLTR 统计法在人类【技术科普】（误报率 {gfp['技术科普']['stat_fpr']*100:.1f}%，均值 PPL={gfp['技术科普']['mean_ppl']:.2f}）与【新闻时评】（误报率 {gfp['新闻时评']['stat_fpr']*100:.1f}%）上同样发生大面积“错杀”（整体 FPR={bm['Stat-PPL-GLTR']['fpr']*100:.1f}%）。这充分印证：无论是新一代强有监督检测器还是统计指标，都会将人类规范严谨写作误判为机器生成。"
    )
    add_bullet(
        doc,
        "缺陷二（零样本曲率检测在跨模型场景下的高漏报）：",
        f"当代理打分模型（0.5B）与实际生成模型（7B）存在尺度与词表偏好差异时，Fast-DetectGPT 在默认校准阈值下的漏报率（FNR）达到 {bm['Fast-DetectGPT']['fnr']*100:.1f}%（检出率仅 {bm['Fast-DetectGPT']['recall_tpr']*100:.1f}%），虽然其排序能力依然优秀（AUROC={bm['Fast-DetectGPT']['auroc']:.4f}），但在实际落地中极易因模型升级迭代而漏放大量新架构大模型（例如 DeepSeek）生成的文本。"
    )
    add_bullet(
        doc,
        "缺陷三（短文本脆弱性与经典文献预训练记忆误报——《背影》vs《匆匆》）：",
        "为检验检测器在前大模型时代经典人类散文上的边界表现，本研究引入 1922 年朱自清《匆匆》节选（435 字）与 1925 年《背影》开头（186 字）进行本地实测。结果显示：对于句长落差较大、意象丰富的《匆匆》，本地 MPU-RoBERTa (zhv3) 给出较低概率（7.8%），但因该名篇早已被广泛纳入大语言模型预训练语料，其因果模型困惑度低至 1.22、Fast-DetectGPT 曲率高达 4.02，直接将融合 AI 概率推高至 41.0%；而在篇幅更短、句式平实顺畅的《背影》节选上，本地 MPU-RoBERTa (zhv3) 亦给出 56.4% 的边界误判（PPL=1.96，曲率 4.02，融合 AI 概率高达 70.8%）。这进一步证明单一统计或分类信号在短文本与高频记忆文本面前并不可靠。"
    )

    # ==================== 第3章 ====================
    add_heading(doc, "3. “去 AI 味”辅助改写引擎设计与攻防对照实验", level=1)
    add_heading(doc, "3.1 中文“去 AI 味”诊断与四档递进改写策略设计", level=2)
    add_body(
        doc,
        "针对中文大语言模型写作常见的“八股开篇（如‘在当今……时代背景下’）、连接词堆砌（‘值得注意的是’‘总而言之’）、句长均齐化及高概率平滑选词”四大特征，本研究在 src/humanizer.py 中构建了“结构诊断 + 递进式改写”辅助工具："
    )
    add_bullet(doc, "S1（套话清洗 + 同义词微扰）：", "基于 30 余条正则模板剥离典型中文大模型连接套话，并结合 jieba 词性标注实施常规近义词局部替换（离线极速，不改变句法骨架）。")
    add_bullet(doc, "S2（纯大模型提示词重述）：", "调用本地 Qwen2.5-7B 配合自然化编辑提示词进行整段重写（模拟市面上常见的单一“换个口吻重写”工具）。")
    add_bullet(doc, "S3（前置句式破除 + 跨文体少样本迁移 + 对数几率闭环精修，核心方案）：", "针对单次零样本改写容易复制 AI 骨架以及 BERT 分类器 [CLS] ‘或门饱和效应’（段内只要残余少数强 AI 句，整段 softmax 即饱和至 99.9%+），设计三级闭环引擎：（1）前置正则打散‘随着…快速发展’‘部分研究…从而…；另一些研究…进而…’‘基于…模型，本文提出…’等八股骨架；（2）采用完全无关领域的 3-Shot 人类研究笔记/百科散文示范引导本地 7B 模型迁移语体并剥离概念词弯引号；（3）以未饱和对数几率（logit_AI - logit_Human）为反馈信号，靶向精修得分最高的红句及相邻双句，且严格保障单调不劣化。")
    add_bullet(doc, "S4（人机协同深度精修）：", "在 S3 闭环输出基础上，结合文体场景择优插入自然括号形式的一线实践注记并确保不抬高 AI 检测分，模拟作者结合真实经验的人工二次精修过程。")

    add_heading(doc, "3.2 检测器规避对照实验结果与机理剖析", level=2)
    es = summary["evasion_summary"]
    rows_ev = []
    ev_order = [
        ("Original_AI", "原始 AI 文本 (基准)"),
        ("S1_Rule_Synonym", "S1: 套话清洗+同义词微扰"),
        ("S2_LLM_Paraphrase", "S2: 纯大模型提示词改写"),
        ("S3_Burstiness_Entropy", "S3: 突发性重构+高困惑度注入"),
        ("S4_Human_In_Loop", "S4: 人机协同深度精修"),
    ]
    for code, cname in ev_order:
        v = es[code]
        rows_ev.append([
            cname,
            f"{v['roberta_tpr']*100:.1f}%",
            f"{v['fast_tpr']*100:.1f}%",
            f"{v['stat_tpr']*100:.1f}%",
            f"{v['ensemble_prob']*100:.1f}%",
            f"{v['ppl']:.1f}",
            f"{v['sent_len_cv']:.3f}",
            f"{v['semantic_similarity']*100:.1f}%",
        ])
    add_styled_table(
        doc,
        ["攻防策略", "MPU-RoBERTa 检出率", "Fast-Detect 检出率", "统计法检出率", "融合 AI 概率", "均值 PPL", "句长 CV", "语义保真度"],
        rows_ev,
        col_widths=[1.8, 0.85, 0.8, 0.75, 0.75, 0.55, 0.55, 0.7],
    )
    add_figure(doc, os.path.join(FIG_DIR, "fig3_evasion_strategies_comparison.png"), "图 3  四类“去 AI 味”规避策略对三类检测器检出率与置信概率的压降效果")
    add_figure(doc, os.path.join(FIG_DIR, "fig5_ppl_burstiness_tradeoff.png"), "图 4  文本特征空间向人类写作区漂移轨迹及语义保真度-规避率权衡分析")

    add_body(
        doc,
        "实验二（24 条多文体 AI 文本 × 5 种状态，共 120 次评测）揭示了面向新一代检测体系的分层攻防图景："
        f"（1）浅层同义词替换（S1）与纯大模型单次提示词改写（S2）不仅语义保留较高（{es['S1_Rule_Synonym']['semantic_similarity']*100:.1f}% 与 {es['S2_LLM_Paraphrase']['semantic_similarity']*100:.1f}%），且在零样本 Fast-DetectGPT（{es['S1_Rule_Synonym']['fast_tpr']*100:.1f}%~{es['S2_LLM_Paraphrase']['fast_tpr']*100:.1f}%）与统计特征上改善有限，在多尺度有监督分类器 MPU-RoBERTa (zhv3) 上仍保持 {es['S1_Rule_Synonym']['roberta_tpr']*100:.1f}%（置信概率 {es['S1_Rule_Synonym']['roberta_prob']*100:.1f}%）满检出；"
        f"（2）本方案 S3 与 S4 通过前置破除八股骨架、少样本语体迁移与对数几率闭环精修，大幅拉高了文本困惑度（PPL 由原始 {es['Original_AI']['ppl']:.2f} 跃升至 {es['S3_Burstiness_Entropy']['ppl']:.2f}~{es['S4_Human_In_Loop']['ppl']:.2f}），成功击穿零样本 Fast-DetectGPT（检出率由 {es['Original_AI']['fast_tpr']*100:.1f}% 骤降至 {es['S3_Burstiness_Entropy']['fast_tpr']*100:.1f}%~{es['S4_Human_In_Loop']['fast_tpr']*100:.1f}%，条件概率曲率由 {es['Original_AI']['fast_curvature']:.2f} 跌穿零线至 {es['S3_Burstiness_Entropy']['fast_curvature']:.2f}~{es['S4_Human_In_Loop']['fast_curvature']:.2f}），并将统计检测检出率由 {es['Original_AI']['stat_tpr']*100:.1f}% 压降至 {es['S3_Burstiness_Entropy']['stat_tpr']*100:.1f}%~{es['S4_Human_In_Loop']['stat_tpr']*100:.1f}%；"
        f"（3）更重要的是，面对新一代多尺度分类器 MPU-RoBERTa (zhv3)，闭环策略同样实现了实质性击穿——全局检出率由 100.0% 降至 S3 的 {es['S3_Burstiness_Entropy']['roberta_tpr']*100:.1f}%（均值 {es['S3_Burstiness_Entropy']['roberta_prob']*100:.1f}%）与 S4 的 {es['S4_Human_In_Loop']['roberta_tpr']*100:.1f}%（均值 {es['S4_Human_In_Loop']['roberta_prob']*100:.1f}%），融合均值由 {es['Original_AI']['ensemble_prob']*100:.1f}% 大幅压降至 {es['S3_Burstiness_Entropy']['ensemble_prob']*100:.1f}%~{es['S4_Human_In_Loop']['ensemble_prob']*100:.1f}%。分文体看，【技术科普】S4 检出率已清零（0.0%，均值 11.5%）、【新闻时评】S4 降至 50.0%（均值 57.7%），而强说教与高度模板化的【课程议论文】抗改写性最强（S4 仍 100.0%）；与此同时，语义相似度维持在 {es['S3_Burstiness_Entropy']['semantic_similarity']*100:.1f}%~{es['S4_Human_In_Loop']['semantic_similarity']*100:.1f}%，提醒使用者在闭环改写后仍须人工复核主谓归属与关键事实（避免局部主语误并）。"
    )

    add_heading(doc, "3.3 规避策略对 KGW 红绿词表水印的衰减破坏实验", level=2)
    ws = summary["watermark_summary"]
    rows_wm = []
    wm_order = [
        ("Original_WM", "原始 KGW 水印文本"),
        ("S1_Rule_Synonym", "S1: 套话清洗+同义词微扰"),
        ("S2_LLM_Paraphrase", "S2: 纯大模型提示词改写"),
        ("S3_Burstiness_Entropy", "S3: 突发性重构+高困惑度注入"),
        ("S4_Human_In_Loop", "S4: 人机协同深度精修"),
    ]
    for code, cname in wm_order:
        v = ws[code]
        rows_wm.append([
            cname,
            f"{v['mean_z_score']:.2f}",
            f"{v['median_z_score']:.2f}",
            f"{v['mean_green_fraction']*100:.1f}%",
            f"{v['survival_rate']*100:.1f}%",
            f"{v['semantic_similarity']*100:.1f}%",
        ])
    add_styled_table(
        doc,
        ["测试状态", "均值 z-score", "中位 z-score", "绿名单 Token 占比", "水印存活率 (z≥4.0)", "语义保真度"],
        rows_wm,
        col_widths=[1.9, 0.9, 0.9, 1.15, 1.15, 0.85],
    )
    add_figure(doc, os.path.join(FIG_DIR, "fig4_watermark_zscore_degradation.png"), "图 5  不同改写策略对 KGW 文本水印 z-score 分布及绿名单比例的破坏退化过程")

    add_body(
        doc,
        f"从表 4 与图 5 可知，KGW 水印对局部词微扰（S1）具有较强的容错性，均值 z-score 仅从 {ws['Original_WM']['mean_z_score']:.2f} 微降至 {ws['S1_Rule_Synonym']['mean_z_score']:.2f}（存活率保持 100%）；"
        f"普通整段重述（S2）虽使 z-score 腰斩至 {ws['S2_LLM_Paraphrase']['mean_z_score']:.2f}，但因保留了大量高频词上下文接续关系，全部 20 条样本依然高于 z=4.0 判定红线；"
        f"而 S3 与 S4 通过大规模打乱前后序 Token 哈希前缀链并替换低频词簇，使绿名单 Token 占比从 {ws['Original_WM']['mean_green_fraction']*100:.1f}% 退化至接近随机基线（25%）的 {ws['S3_Burstiness_Entropy']['mean_green_fraction']*100:.1f}%~{ws['S4_Human_In_Loop']['mean_green_fraction']*100:.1f}%，均值 z-score 跌穿 4.0 红线至 {ws['S3_Burstiness_Entropy']['mean_z_score']:.2f}~{ws['S4_Human_In_Loop']['mean_z_score']:.2f}，水印存活率骤降至 35%~45%，揭示了基于词表邻接哈希的文本水印在强结构重述攻击下的固有限度。"
    )

    add_heading(doc, "3.4 典型改写样例实证对照", level=2)
    sc = summary["sample_showcases"][0]
    add_body(doc, f"以主对照集样本【{sc['topic']}】为例：原始 AI 文本（398 字）在本地 MPU-RoBERTa (zhv3) 检测概率为 {sc['variants']['Original_AI']['roberta_ai_prob']*100:.2f}%、融合概率 {sc['variants']['Original_AI']['ensemble_ai_prob']*100:.2f}%（PPL={sc['variants']['Original_AI']['ppl']:.2f}）；经新版闭环 S3/S4 改写后，PPL 跃升至 {sc['variants']['S3_Burstiness_Entropy']['ppl']:.2f}~{sc['variants']['S4_Human_In_Loop']['ppl']:.2f}、句长 CV 提升至 {sc['variants']['S3_Burstiness_Entropy']['sent_len_cv']:.3f}，MPU-RoBERTa (zhv3) 概率由近 100% 降至 {sc['variants']['S3_Burstiness_Entropy']['roberta_ai_prob']*100:.2f}%（S4 为 {sc['variants']['S4_Human_In_Loop']['roberta_ai_prob']*100:.2f}%）。", bold_prefix="（1）主对照集样本改写对比：")
    add_body(doc, "在跨模型学术文本实测中，典型管理学学术摘要（远程办公绩效）经新版闭环 S3 改写后，综合 AI 概率由 82.0% 降至 11.1%（MPU-RoBERTa zhv3 由 100.0% 降至 9.3%，句级高亮由 7 红清零为 0 红 4 黄 3 绿）；DeepSeek 学术论文正文经 S3 改写后，综合 AI 概率由 79.4% 降至 16.4%（zhv3 由 96.8% 降至 20.0%，3 红清零为 0 红 1 黄 2 绿）。这表明在白盒检测信号可见的闭环场景下，新一代多尺度分类器同样存在可被靶向绕过的脆弱窗口，因此绝不能将文本 AI 检测结果作为判定学术不端的唯一依据。", bold_prefix="（2）跨模型学术文本闭环实测：")

    # ==================== 第4章 ====================
    add_heading(doc, "4. 教师端四维多模态综合研判流程设计", level=1)
    add_body(
        doc,
        "基于前文实证——单一检测器无论新旧均存在致命缺陷：统计法在科普文本误报高达 90%，升级后的多尺度 MPU-RoBERTa (zhv3) 虽可准确抓住 DeepSeek 等现代大模型，却又对人类规范【学术摘要】产生 60% 误报并误伤短文《背影》；而零样本 Fast-DetectGPT 在跨模型（0.5B→7B）和 S3 改写下又会出现 52.5%~95.8% 的漏报——高校课程考核绝不能仅凭单一 AI 检测率直接认定学生作弊。"
        "为此，本研究在 src/teacher_judge.py 中设计了一套“文本信号权重封顶、过程行为与口头核验优先”的教师端四维多模态综合研判框架："
    )
    add_bullet(doc, "维度一 · 文本检测校准信号（风险权重上限 25 分）：", "综合 RoBERTa、Fast-DetectGPT 与水印信号，但内置文体与字数折减系数（不足 200 字下调 40% 权重，学术摘要/公文规范下调 20% 权重），并设立刚性反证红线——若其余三项过程证据完整，总风险分强制封顶，绝不“唯检测率定罪”。")
    add_bullet(doc, "维度二 · 写作过程留痕核验（风险权重上限 30 分）：", "直接解析学生提交 .docx 文件底层 XML 元数据（docProps/core.xml 与 app.xml）获取真实修订次数与累计编辑时长，结合 Git 提交记录、提纲草稿与单次大段粘贴比例评估创作真实性。")
    add_bullet(doc, "维度三 · 跨模态事实与引用核验（风险权重上限 20 分）：", "核查参考文献 DOI/标题是否存在大模型“幻觉虚构”，以及代码运行日志、实验图表数据与正文论述是否前后自洽。")
    add_bullet(doc, "维度四 · 历史文风基线与 3 分钟口头微答辩（风险权重上限 25 分）：", "比对学生过往平时作业基线文风偏移度，并由系统依据学生正文自动生成 3 道针对核心推导、过程修改细节与边界迁移的微答辩追问卡，完成最终闭环认定。")

    add_figure(doc, os.path.join(FIG_DIR, "fig6_multimodal_judgment_comparison.png"), "图 6  教师端四维多模态综合研判在四类教学场景的风险拆解及防误判/防漏判成效对比")

    mm_acc = summary["multimodal_eval"]
    add_body(
        doc,
        f"如图 6 所示，在涵盖“A: 严谨原创高误报”“B: 合规 AI 润色+完整留痕”“C: 深度去 AI 味绕过代写”“D: 直接粘贴代写”四类共 20 例教学仿真测试中，仅凭单一文本 AI 检测器的研判准确率骤降至 {mm_acc['single_detector_accuracy']*100:.1f}%（不仅把场景 A/B 严谨原创与合规润色全部错杀，还被场景 C 闭环去 AI 味代写样本彻底骗过而 100% 漏放）；"
        f"而引入四维多模态综合研判框架后，准确区分“合规辅助”与“恶意代写”的准确率仍稳居 {mm_acc['multimodal_framework_accuracy']*100:.1f}%（误判率与漏判率均为 0%，场景 A/B 综合风险均分仅 16.4~17.4 分，场景 C/D 分别达到 64.7 分与 82.2 分），并形成“绿灯放行—蓝灯补声明—黄灯微答辩—红灯正式质询”四级规范处置闭环。"
    )

    # ==================== 第5章 ====================
    add_heading(doc, "5. 技术边界、伦理风险与合规治理分析", level=1)
    add_bullet(
        doc,
        "1. 信息论视角下的不可消除技术边界：",
        "根据 Sadasivan 等人建立的统计可分辨性极限理论，随着大语言模型生成分布 P_M 与人类自然写作分布 P_H 之间的总变差距离（TV Distance）不断缩小，任何无先验约束的被动检测器在固定低误报率下的检出上界都将趋近于随机猜测；而在主动水印侧，KGW 等词表分布偏移水印必然受限于“低熵文本不可嵌、强语义等价改写可擦除”的根本瓶颈。"
    )
    add_bullet(
        doc,
        "2. 学术诚信风险与“去 AI 味”工具的双刃剑效应：",
        "过度依赖去 AI 味改写工具不仅会诱发整篇代写与逃避监管的学术不端行为，而且如实验二所示，强行注入高困惑度词簇会导致语义保真度下降至 57% 左右，破坏学术表达的严谨性与事实准确性，甚至产生“为了躲避机器检测而人为把好文章改烂”的逆向淘汰。"
    )
    add_bullet(
        doc,
        "3. 版权溯源水印保护与合规红线：",
        "文本数字水印除用于教育防作弊外，还承担着模型输出版权归属、防范 AI 合成数据污染后续模型训练语料（Model Collapse）以及虚假新闻溯源等公共安全职责。本研究明确将工具定位为“辅助诊断自然度与开展攻防机理教学”，严禁将其用于抹除官方版权溯源水印或辅助课程考核作弊。"
    )
    add_bullet(
        doc,
        "4. 高校分级治理建议：",
        "建议高校在课程大纲中明确区分“禁止类（整篇代写、伪造数据引用）”与“声明后允许类（语法润色、结构诊断）”，推行作业过程文档（修订记录/Git Commit）留存制度，并将 AI 检测率严格降格为触发人工复核的参考信号而非处罚依据。"
    )

    # ==================== 第6章 ====================
    add_heading(doc, "6. 拓展实现：交互式攻防诊断与教师研判 Web 平台", level=1)
    add_body(
        doc,
        "为提升研究成果的工程可用性，本项目基于 Streamlit 自主开发了集成式 Web 实验平台（app.py），并提供双端一键启动脚本（start_app.bat + start_app.ps1，自动拉起 E 盘本地 Ollama 推理服务），包含三大交互工作台："
        "（1）“去 AI 味”诊断与多策略润色对比台：支持直接上传整篇 .docx/.txt 论文或任意长度正文粘贴，底层采用语义切分滑动窗汇总推理与结构保护机制（自动识别并原样保留 Markdown 标题与摘要关键词行，防止长文截断与标题幻觉污染），结合段落上下文校准的句级融合（MPU-RoBERTa zhv3 + 所属自然段概率 + 单句 PPL/GLTR/曲率）给出红/黄/绿/灰四色风险高亮、改写前后总览对比、S1~S4 逐段闭环改写进度追踪及全文 .txt 导出；"
        "（2）教师端四维多模态综合研判台：支持上传学生 .docx 文档一键解析底层修订次数与编辑时长，结合核验滑块自动输出分级处置建议与 3 道定制化口头微答辩追问卡；"
        "（3）课程实验数据与高清图表可视化看板，方便教学演示与一键复现。"
    )

    # ==================== 参考文献 ====================
    add_heading(doc, "参考文献", level=1)
    refs = [
        "[1] Kirchenbauer J, Geiping J, Wen Y, et al. A Watermark for Large Language Models[C]//Proceedings of the 40th International Conference on Machine Learning (ICML). 2023: 17061-17084.",
        "[2] Bao G, Zhao Y, Teng Z, et al. Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature[C]//International Conference on Learning Representations (ICLR). 2024.",
        "[3] Mitchell E, Lee Y, Khazatsky A, et al. DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature[C]//Proceedings of the 40th International Conference on Machine Learning (ICML). 2023: 24950-24962.",
        "[4] Guo B, Zhang X, Wang Z, et al. How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection[J]. arXiv preprint arXiv:2301.07597, 2023.",
        "[5] Gehrmann S, Strobelt H, Rush A M. GLTR: Statistical Detection and Visualization of Generated Text[C]//Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics: System Demonstrations. 2019: 111-116.",
        "[6] Krishna K, Song Y, Karpinska M, et al. Paraphrasing Evades Detectors of AI-Generated Text, but Retrieval is an Effective Defense[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023, 36.",
        "[7] Sadasivan V S, Kumar A, Balasubramanian S, et al. Can AI-Generated Text be Reliably Detected?[J]. arXiv preprint arXiv:2303.11156, 2023.",
        "[8] Pan L, Liu A, He Z, et al. MarkLLM: An Open-Source Toolkit for LLM Watermarking[C]//Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: System Demonstrations. 2024: 61-71.",
        "[9] He X, Shen X, Chen Z, et al. MGTBench: Benchmarking Machine-Generated Text Detection[C]//Proceedings of the 2024 ACM SIGSAC Conference on Computer and Communications Security (CCS). 2024.",
        "[10] Liang W, Yuksekgonul M, Mao Y, et al. GPT detectors are biased against non-native English writers[J]. Patterns, 2023, 4(7): 100779.",
        "[11] 中华人民共和国教育部科学技术与信息化司. 高等学校学术不端行为调查处理实施细则及生成式人工智能教学应用规范研究[Z]. 2024.",
        "[12] Tian Y, Chen H, Wang X, et al. Multiscale Positive-Unlabeled Detection of AI-Generated Texts[C]//International Conference on Learning Representations (ICLR). 2024.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        r = p.add_run(ref)
        r.font.size = Pt(9.5)
        r.font.name = "宋体"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    out_path = os.path.join(REPORT_DIR, "课程分析报告.docx")
    doc.save(out_path)
    print(f"[DONE] Word 课程分析报告已生成: {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


if __name__ == "__main__":
    build_report()
