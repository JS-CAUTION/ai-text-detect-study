"""
teacher_judge.py
教师端多模态综合研判流程引擎（回应“不能仅凭检测结果直接认定作弊”要求）：
融合 4 大证据模态（文本检测信号 [封顶权重25%] + 文档修订过程行为特征 [30%] + 跨模态事实与引用核验 [20%]
+ 历史文风偏移与口头微答辩表现 [25%]），输出分级处置建议与针对性口头追问清单。
"""
import io
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from detectors import split_chinese_sentences


@dataclass
class ProcessTelemetry:
    revision_count: int = 12          # Word/Git 修订保存次数
    total_edit_minutes: int = 90      # 累计编辑时长（分钟）
    large_paste_ratio: float = 0.15   # 单次大段粘贴字数占比 (0~1)
    has_outline_drafts: bool = True   # 是否保留提纲/初稿过程文件


@dataclass
class CrossModalVerification:
    citation_verified_ratio: float = 1.0  # 参考文献 DOI/真实性核验通过率 (0~1)
    code_figure_consistency: float = 1.0  # 代码/图表实验数据与正文一致性 (0~1)
    style_drift_score: float = 0.20       # 与学生过往平时作业文风偏移度 (0=完全一致, 1=剧烈突变)


def extract_docx_telemetry(docx_bytes: bytes) -> dict:
    """从学生提交的 .docx 文件元数据 (docProps/core.xml & app.xml) 自动提取真实修订次数与编辑总时长。"""
    meta = {
        "creator": "未知",
        "revision_count": 1,
        "total_edit_minutes": 0,
        "created": "",
        "modified": "",
        "words": 0,
    }
    try:
        with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
            if "docProps/core.xml" in zf.namelist():
                root = ET.fromstring(zf.read("docProps/core.xml"))
                for elem in root.iter():
                    tag = elem.tag.split("}")[-1]
                    if tag == "creator" and elem.text:
                        meta["creator"] = elem.text
                    elif tag == "revision" and elem.text and elem.text.isdigit():
                        meta["revision_count"] = int(elem.text)
                    elif tag == "created" and elem.text:
                        meta["created"] = elem.text
                    elif tag == "modified" and elem.text:
                        meta["modified"] = elem.text
            if "docProps/app.xml" in zf.namelist():
                root = ET.fromstring(zf.read("docProps/app.xml"))
                for elem in root.iter():
                    tag = elem.tag.split("}")[-1]
                    if tag == "TotalTime" and elem.text and elem.text.isdigit():
                        meta["total_edit_minutes"] = int(elem.text)
                    elif tag == "Words" and elem.text and elem.text.isdigit():
                        meta["words"] = int(elem.text)
    except Exception:
        pass
    return meta


def generate_oral_defense_questions(text: str) -> list[str]:
    """从学生提交文本中自动抽取核心概念与论断，生成 3 道教师 3 分钟微答辩追问卡。"""
    sents = split_chinese_sentences(text)
    longest = sorted(sents, key=len, reverse=True)[:2]
    questions = []
    if longest:
        snippet = longest[0][:38] + ("……" if len(longest[0]) > 38 else "")
        questions.append(f"【追问1·核心推导】你在文中写道“{snippet}”，请用自己的话解释该结论的前提条件与反例边界？")
    if len(longest) >= 2:
        snippet2 = longest[1][:36] + ("……" if len(longest[1]) > 36 else "")
        questions.append(f"【追问2·过程溯源】针对文中“{snippet2}”这一论述，你当时对比了哪几篇具体文献或实验失败记录才敲定这个写法？")
    else:
        questions.append("【追问2·过程溯源】请简述这篇作业从最初提纲到定稿删改最大的一处段落及其修改原因。")
    questions.append("【追问3·迁移思辨】如果将本文的核心方案迁移到资源受限或对抗更强的极端场景，哪一个环节会最先失效？为什么？")
    return questions


def evaluate_multimodal_judgment(
    detector_metrics: dict,
    genre: str,
    process: ProcessTelemetry,
    cross_modal: CrossModalVerification,
    oral_defense_score: float | None = None,  # None 表示尚未进行口头核验；0~100 表示教师答辩打分
    text_for_questions: str = "",
) -> dict:
    """
    四维证据链综合研判：
    - 维度 1：多检测器交叉信号（最高仅占 25 分风险值，并对短文本/公文摘要自动做误报折减！）
    - 维度 2：写作过程留痕风险（最高 30 分）
    - 维度 3：跨模态引用与代码图表一致性风险（最高 20 分）
    - 维度 4：历史文风突变与口头答辩核验风险（最高 25 分）
    """
    notes = []

    # 1. 文本检测信号 (0 ~ 25)
    raw_ai_prob = detector_metrics.get("ensemble_ai_prob", 0.5)
    wm_flag = detector_metrics.get("watermark_detected", False)
    char_len = detector_metrics.get("char_len", 300)

    calibration_factor = 1.0
    if char_len < 200:
        calibration_factor *= 0.60
        notes.append("文本长度不足 200 字，处于统计检测高误报区间，已自动下调文本检测权重 40%。")
    if genre in ["学术摘要", "公文规范"]:
        calibration_factor *= 0.80
        notes.append(f"文体为【{genre}】，规范术语密度高易触发低困惑度误报，已应用文体基线校准。")

    text_risk = min(25.0, (raw_ai_prob * 21.0 + (4.0 if wm_flag else 0.0)) * calibration_factor)

    # 2. 过程行为留痕风险 (0 ~ 30)
    rev_risk = 10.0 if process.revision_count <= 2 else (4.0 if process.revision_count <= 5 else 0.0)
    time_risk = 10.0 if process.total_edit_minutes < 10 else (4.0 if process.total_edit_minutes < 25 else 0.0)
    paste_risk = min(6.0, process.large_paste_ratio * 6.5)
    draft_risk = 0.0 if process.has_outline_drafts else 4.0
    process_risk = min(30.0, rev_risk + time_risk + paste_risk + draft_risk)
    if process_risk <= 5.0 and raw_ai_prob >= 0.70:
        notes.append("【关键反证】虽然文本 AI 检测分偏高，但文档具备完整的多轮编辑时长与过程草稿记录，高度疑似误报或合规润色！")

    # 3. 跨模态与事实核验风险 (0 ~ 20)
    cite_risk = (1.0 - cross_modal.citation_verified_ratio) * 12.0
    fig_risk = (1.0 - cross_modal.code_figure_consistency) * 8.0
    cross_risk = min(20.0, cite_risk + fig_risk)
    if cross_modal.citation_verified_ratio < 0.7:
        notes.append("检出虚假/幻觉参考文献条目，属于生成式模型直接代写的强风险信号。")

    # 4. 文风偏移与口头答辩风险 (0 ~ 25)
    if oral_defense_score is None:
        # 尚未答辩时，仅依据历史文风偏移度估算初筛风险
        defense_risk = cross_modal.style_drift_score * 18.0
        stage = "初筛阶段（待口头微答辩复核）"
    else:
        oral_risk = max(0.0, (100.0 - oral_defense_score) / 100.0) * 18.0
        defense_risk = min(25.0, oral_risk + cross_modal.style_drift_score * 7.0)
        stage = "终审阶段（已完成口头微答辩）"

    total_risk = round(text_risk + process_risk + cross_risk + defense_risk, 1)

    # 红线保护规则：仅文本检测高、但其余三项证据均无异常时，强制封顶为“合规/需补充说明”，绝不直接判作弊
    if process_risk <= 6.0 and cross_risk <= 3.0 and (oral_defense_score is None or oral_defense_score >= 75):
        total_risk = min(total_risk, 38.0)

    if total_risk < 28:
        level = "绿灯 · 原创/合规辅助通过"
        action = "认定为学生独立完成或合规语法润色，正常评阅给分，无需扣分。"
    elif total_risk < 52:
        level = "蓝灯 · 建议补充AI使用声明"
        action = "文本存在一定生成式润色痕迹，但过程链较完整；要求学生按课程规范补交《AI工具辅助使用声明》即可。"
    elif total_risk < 74:
        level = "黄灯 · 需提交过程草稿并微答辩复核"
        action = "存在过程留痕不足或局部文风突变，不得直接判零分；请使用下方自动生成的 3 道追问卡开展 3~5 分钟口头核验。"
    else:
        level = "红灯 · 多维证据链指向重度代写（启动质询）"
        action = "文本特征、过程行为缺失、幻觉引用及答辩失分形成交叉闭环证据链，建议提交教学委员会启动正式学术诚信质询与重写程序。"

    return {
        "stage": stage,
        "total_risk_score": total_risk,
        "breakdown": {
            "文本检测校准信号 (上限25)": round(text_risk, 1),
            "写作过程留痕风险 (上限30)": round(process_risk, 1),
            "跨模态与引用核验 (上限20)": round(cross_risk, 1),
            "文风基线与答辩核验 (上限25)": round(defense_risk, 1),
        },
        "decision_level": level,
        "recommended_action": action,
        "diagnostic_notes": notes,
        "oral_questions": generate_oral_defense_questions(text_for_questions) if text_for_questions else [],
    }
