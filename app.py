"""
app.py
《开源人工智能》课程拓展演示系统：
面向中文写作场景的“去 AI 味”辅助润色诊断工具 & 教师端多模态综合研判平台 (Streamlit)
声明：本系统仅用于文本 AI 检测机理教学、攻防边界验证与合规写作表达优化，严禁用于学术作弊或消除版权水印。
"""
import os
import sys
import io
import html
import json
import importlib
from docx import Document
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

import detectors
import humanizer
import teacher_judge

importlib.reload(detectors)
importlib.reload(humanizer)
importlib.reload(teacher_judge)

from detectors import OpenSourceDetectorSuite
from humanizer import (
    diagnose_ai_tells,
    split_paragraphs_for_rewrite,
    rewrite_s1_rule_synonym,
    rewrite_s2_llm_paraphrase,
    rewrite_s3_burstiness_entropy,
    rewrite_s4_human_in_loop,
)
from teacher_judge import (
    ProcessTelemetry,
    CrossModalVerification,
    extract_docx_telemetry,
    evaluate_multimodal_judgment,
)

st.set_page_config(page_title="中文文本 AI 检测、去 AI 味诊断与教师多模态研判平台", layout="wide")


@st.cache_resource(show_spinner="正在加载本地开源中文检测器 (MPU-RoBERTa zhv3 + Qwen2.5-0.5B Fast-DetectGPT + KGW)...")
def load_detector_suite(_ver: str = "v4_closed_loop_20261219"):
    return OpenSourceDetectorSuite()


def render_highlighted_sentences(sent_scores: list[dict]) -> str:
    blocks = []
    for item in sent_scores:
        txt = html.escape(item["sentence"])
        if item.get("is_heading"):
            blocks.append(
                f'<div style="background:#F3F4F6; border-left:3px solid #9CA3AF; color:#374151; '
                f'padding:3px 8px; margin:6px 0 4px 0; border-radius:4px; font-weight:600;">{txt}</div>'
            )
            continue
        p = item["ai_prob"]
        rp = item.get("roberta_prob", p)
        ppl = item.get("ppl", 0.0)
        if p >= 0.65:
            bg, bd = "#FEE2E2", "#EF4444"
        elif p >= 0.40:
            bg, bd = "#FEF3C7", "#F59E0B"
        else:
            bg, bd = "#DCFCE7", "#22C55E"
        blocks.append(
            f'<span title="句级融合 AI 概率: {p*100:.1f}% (zhv3分类器={rp*100:.1f}%, 句PPL={ppl})" '
            f'style="background:{bg}; border-bottom:2px solid {bd}; '
            f'padding:2px 4px; margin:2px; border-radius:4px; line-height:1.9; display:inline;">{txt}</span>'
        )
    return "<div style='font-size:15px;'>" + " ".join(blocks) + "</div>"


def extract_text_from_upload(uploaded_file) -> str:
    raw_bytes = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        return "\n\n".join([p.text.strip() for p in doc.paragraphs if p.text.strip()])
    return raw_bytes.decode("utf-8", errors="ignore").strip()


st.title("面向中文写作场景的 AI 检测、去 AI 味辅助与教师综合研判平台")
st.info("合规声明：本系统仅用于课程技术原理研究、检测器鲁棒性攻防验证及写作表达自然度优化，禁止用于学术作弊或消除版权溯源水印。")

tab1, tab2, tab3 = st.tabs(["1. “去 AI 味”诊断与多策略辅助润色", "2. 教师端四维多模态综合研判台", "3. 课程对照实验看板与图表"])

with tab1:
    st.subheader("文本 AI 特征诊断与合规“去 AI 味”辅助润色（支持整篇长论文分段无截断处理）")
    default_txt = (
        "在当今数字化转型不断深入的时代背景下，人工智能技术的发展正在深刻改变高等教育与学术研究的传统范式。"
        "值得注意的是，大语言模型不仅能够高效完成文献综述与文本润色，还在跨学科知识整合方面展现出显著优势。"
        "然而，凡事皆有两面性，过度依赖生成式人工智能也会带来学术诚信风险与独立思考能力退化等诸多挑战。"
        "总而言之，高校应当建立健全科学合理的评估机制，在拥抱技术创新的同时守住学术道德底线。"
    )
    if "tab1_text_input" not in st.session_state:
        st.session_state["tab1_text_input"] = default_txt
    up_doc = st.file_uploader("可选：直接上传整篇论文/文档（.docx 或 .txt）自动导入全文", type=["docx", "txt"], key="tab1_upload")
    if up_doc is not None and st.session_state.get("tab1_last_file") != up_doc.name:
        st.session_state["tab1_text_input"] = extract_text_from_upload(up_doc)
        st.session_state["tab1_last_file"] = up_doc.name

    col_in, col_ctrl = st.columns([3, 1.2])
    with col_in:
        src_text = st.text_area(
            "输入待诊断/待润色的中文论文或段落（不限字数，超长文本将自动按段切分并滑动窗汇总评测）：",
            height=220,
            key="tab1_text_input",
        )
        n_chars = len(src_text.strip())
        n_chunks = len(split_paragraphs_for_rewrite(src_text)) if src_text.strip() else 0
        st.caption(f"当前文本长度：{n_chars} 字（系统将自动切分为 {n_chunks} 个语义段落逐段处理，不截断原文）")
    with col_ctrl:
        strategy = st.selectbox(
            "选择辅助润色/攻防验证策略：",
            [
                "S1: 套话清洗 + 同义词微扰（极速离线）",
                "S2: 纯大模型单次提示词重述（基准对比）",
                "S3: 句式去模板 + 少样本迁移 + 检测闭环精修（推荐）",
                "S4: 人机协同深度精修（含实践锚点注记）",
            ],
            index=2,
        )
        genre_opt = st.selectbox("所属写作场景：", ["学术论文 / 综述", "课程议论文", "学术摘要", "新闻时评", "技术科普"])
        run_btn = st.button("运行检测诊断与改写对比", type="primary", width="stretch")

    if run_btn and src_text.strip():
        suite = load_detector_suite()
        prog_bar = st.progress(0, text="正在对原文执行全篇无截断检测与特征诊断...")
        orig_metrics = suite.evaluate_all(src_text)
        orig_sents = suite.score_sentences_fused(src_text)
        orig_diag = diagnose_ai_tells(src_text)

        def on_rewrite_progress(done: int, total: int):
            pct = 15 + int(65 * done / max(total, 1))
            prog_bar.progress(pct, text=f"正在逐段改写处理：{done} / {total} 段...")

        if strategy.startswith("S1"):
            rewritten = rewrite_s1_rule_synonym(src_text)
            prog_bar.progress(80, text="正在对改写全文执行多维复检...")
        elif strategy.startswith("S2"):
            rewritten = rewrite_s2_llm_paraphrase(src_text, progress_cb=on_rewrite_progress)
        elif strategy.startswith("S3"):
            rewritten = rewrite_s3_burstiness_entropy(
                src_text, progress_cb=on_rewrite_progress, genre=genre_opt, detector_suite=suite
            )
        else:
            rewritten = rewrite_s4_human_in_loop(
                src_text, genre=genre_opt, progress_cb=on_rewrite_progress, detector_suite=suite
            )

        prog_bar.progress(85, text="正在对改写全文执行全篇复检与句级高亮...")
        new_metrics = suite.evaluate_all(rewritten)
        new_sents = suite.score_sentences_fused(rewritten)
        prog_bar.progress(100, text="全篇检测与改写对比完成！")

        st.info(
            f"原文检测：综合 AI 概率 {orig_metrics['ensemble_ai_prob']*100:.1f}%（zhv3 分类器 {orig_metrics['roberta_ai_prob']*100:.1f}%）"
            f"  →  改写后：综合 AI 概率 {new_metrics['ensemble_ai_prob']*100:.1f}%（zhv3 分类器 {new_metrics['roberta_ai_prob']*100:.1f}%）"
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("综合 AI 概率", f"{new_metrics['ensemble_ai_prob']*100:.1f}%", f"{(new_metrics['ensemble_ai_prob']-orig_metrics['ensemble_ai_prob'])*100:+.1f}%", delta_color="inverse")
        c2.metric("MPU-RoBERTa(zhv3) AI概率", f"{new_metrics['roberta_ai_prob']*100:.1f}%", f"{(new_metrics['roberta_ai_prob']-orig_metrics['roberta_ai_prob'])*100:+.1f}%", delta_color="inverse")
        c3.metric("Fast-DetectGPT 曲率", f"{new_metrics['fast_detectgpt_curvature']:.2f}", f"{new_metrics['fast_detectgpt_curvature']-orig_metrics['fast_detectgpt_curvature']:+.2f}", delta_color="inverse")
        c4.metric("困惑度 (PPL)", f"{new_metrics['ppl']:.1f}", f"{new_metrics['ppl']-orig_metrics['ppl']:+.1f}")
        c5.metric("句长突发性 (CV)", f"{new_metrics['sent_len_cv']:.2f}", f"{new_metrics['sent_len_cv']-orig_metrics['sent_len_cv']:+.2f}")

        st.caption("颜色图例：🔴 红底 = 该句融合 AI 疑似度高（≥65%）｜ 🟡 黄底 = 疑似边界（40%~65%）｜ 🟢 绿底 = 表达自然（<40%）｜ ⬜ 灰底 = 标题/关键词行（原样保留）。鼠标悬停可看单句概率与困惑度。")
        st.caption("提示：S1/S2 仅做表层微调或单次提示词重述，难以绕过新一代 zhv3 检测器；S3/S4 通过前置句式去模板、跨文体少样本语体迁移与对数几率闭环精修，可在保留核心事实与数字的前提下显著降低 AI 疑似度。")
        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown("#### 原文句级 AI 风险高亮")
            st.markdown(render_highlighted_sentences(orig_sents), unsafe_allow_html=True)
            st.markdown("**自动识别出的“AI 味”结构诊断：**")
            if orig_diag["issues"]:
                for iss in orig_diag["issues"]:
                    st.write(f"- {iss}")
            else:
                st.write("- 未检出明显中文八股套话。")
        with right_col:
            st.markdown("#### 改写后文本及句级高亮对比")
            st.markdown(render_highlighted_sentences(new_sents), unsafe_allow_html=True)
            st.text_area("可复制的改写文本（建议人工二次校对逻辑与事实）：", value=rewritten, height=180)
            st.download_button(
                "导出改写后全文 (.txt)",
                data=rewritten.encode("utf-8"),
                file_name="rewritten_output.txt",
                mime="text/plain",
            )

with tab2:
    st.subheader("教师端多模态综合研判流程（拒绝“唯检测率定作弊”）")
    st.caption("核心原则：文本 AI 检测信号权重严格封顶 25%，必须与文档修订轨迹、引用真实性及 3 分钟口头微答辩形成交叉证据链。")

    col_a, col_b = st.columns([1.2, 1.1])
    with col_a:
        if "teacher_text" not in st.session_state:
            st.session_state["teacher_text"] = default_txt
        uploaded_docx = st.file_uploader("可选：上传学生提交的 .docx 作业（自动提取全文、修订次数与编辑时长）", type=["docx"])
        doc_meta = extract_docx_telemetry(uploaded_docx.getvalue()) if uploaded_docx else None
        if uploaded_docx and st.session_state.get("tab2_last_file") != uploaded_docx.name:
            st.session_state["teacher_text"] = extract_text_from_upload(uploaded_docx)
            st.session_state["tab2_last_file"] = uploaded_docx.name
        if doc_meta:
            st.success(f"已解析 Word 元数据：作者={doc_meta['creator']} | 修订次数={doc_meta['revision_count']} | 累计编辑时长={doc_meta['total_edit_minutes']} 分钟")
        stu_text = st.text_area("学生作业正文（支持整篇导入或粘贴）：", height=180, key="teacher_text")
        stu_genre = st.selectbox("作业文体（用于误报基线校准）：", ["课程议论文", "学术摘要", "公文规范", "技术科普", "新闻时评"], key="teacher_genre")

    with col_b:
        st.markdown("**过程行为与跨模态核验录入**")
        rev_cnt = st.number_input("文档修订保存/Git 提交次数", min_value=1, max_value=200, value=int(doc_meta["revision_count"]) if doc_meta else 12)
        edit_min = st.number_input("累计有效编辑时长（分钟）", min_value=1, max_value=2000, value=max(1, int(doc_meta["total_edit_minutes"])) if doc_meta else 75)
        paste_ratio = st.slider("单次大段粘贴字数占比", 0.0, 1.0, 0.15, 0.05)
        has_draft = st.checkbox("已提交提纲/实验笔记/初稿过程留痕", value=True)
        cite_ok = st.slider("参考文献 DOI 与原文真实性核验通过率", 0.0, 1.0, 1.0, 0.05)
        fig_ok = st.slider("实验代码/图表与正文结论一致性", 0.0, 1.0, 1.0, 0.05)
        style_drift = st.slider("与该生过往平时作业文风偏移度（0一致~1剧变）", 0.0, 1.0, 0.20, 0.05)
        use_oral = st.checkbox("已完成 3 分钟口头微答辩", value=False)
        oral_score = st.slider("口头微答辩掌握度评分（0~100）", 0, 100, 85) if use_oral else None

    if st.button("生成教师端多模态综合研判单", type="primary"):
        suite = load_detector_suite()
        det_m = suite.evaluate_all(stu_text)
        res = evaluate_multimodal_judgment(
            detector_metrics=det_m,
            genre=stu_genre,
            process=ProcessTelemetry(rev_cnt, edit_min, paste_ratio, has_draft),
            cross_modal=CrossModalVerification(cite_ok, fig_ok, style_drift),
            oral_defense_score=oral_score,
            text_for_questions=stu_text,
        )
        st.divider()
        st.markdown(f"### 研判结论：{res['decision_level']} （综合风险分：{res['total_risk_score']} / 100 · {res['stage']}）")
        st.write(f"**处置建议**：{res['recommended_action']}")

        b_cols = st.columns(4)
        for col_ui, (k, v) in zip(b_cols, res["breakdown"].items()):
            col_ui.metric(k, f"{v} 分")

        if res["diagnostic_notes"]:
            st.warning("**系统校准与反证提示：**\n" + "\n".join([f"- {n}" for n in res["diagnostic_notes"]]))

        st.markdown("#### 自动生成的 3 分钟口头微答辩追问卡")
        for q in res["oral_questions"]:
            st.write(f"- {q}")

with tab3:
    st.subheader("课程对照实验统计汇总与高清图表")
    fig_dir = os.path.join(BASE_DIR, "figures")
    summary_path = os.path.join(BASE_DIR, "data", "processed", "experiment_summary.json")
    if os.path.exists(summary_path):
        summary = json.load(open(summary_path, encoding="utf-8"))
        st.json(summary["baseline_metrics"])
    figs = [
        ("图1：三类开源检测器 ROC 曲线与误报/漏报对比", "fig1_detector_roc_and_metrics.png"),
        ("图2：四类中文文体人类原创文本误报率分析", "fig2_genre_false_positive_analysis.png"),
        ("图3：四类去 AI 味规避策略对检出率与置信概率的影响", "fig3_evasion_strategies_comparison.png"),
        ("图4：规避攻击对 KGW 红绿词表水印 z-score 的破坏衰减", "fig4_watermark_zscore_degradation.png"),
        ("图5：困惑度-突发性特征空间漂移与语义保真度权衡", "fig5_ppl_burstiness_tradeoff.png"),
        ("图6：单一检测一刀切 vs 教师端四维多模态综合研判效果", "fig6_multimodal_judgment_comparison.png"),
    ]
    for title, fname in figs:
        fpath = os.path.join(fig_dir, fname)
        if os.path.exists(fpath):
            st.markdown(f"**{title}**")
            st.image(fpath, width="stretch")
