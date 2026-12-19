"""
02_run_experiments.py
运行完整四组攻防与研判对照实验并落盘全部 CSV / JSON 原始实验数据：
- 实验一 (exp1_baseline_detection.csv)：三类开源检测器（MPU-RoBERTa zhv3 / Fast-DetectGPT / PPL+Burstiness+GLTR）与 KGW 水印在 4 大中文文体上的基础检出率、AUROC、误报率(FPR)与漏报率(FNR)评测；
- 实验二 (exp2_evasion_comparison.csv)：4 种“去 AI 味”规避策略 (S1~S4) 在 24 条多文体 AI 文本上的绕过效果、困惑度/突发性迁移及语义保真度对照实验；
- 实验三 (exp3_watermark_evasion.csv)：4 种规避策略对 20 条 KGW 红绿词表水印样本的绿名单占比与 z-score 衰减破坏评测；
- 实验四 (exp4_multimodal_simulation.csv)：单一文本检测一刀切 vs 教师端四维多模态综合研判框架在典型教学场景中的防误判/防漏判仿真对比。
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import jieba
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

PROC_DIR = os.path.join(BASE_DIR, "data", "processed")

from detectors import OpenSourceDetectorSuite
from humanizer import (
    diagnose_ai_tells,
    rewrite_s1_rule_synonym,
    rewrite_s2_llm_paraphrase,
    rewrite_s3_burstiness_entropy,
    rewrite_s4_human_in_loop,
)
from teacher_judge import ProcessTelemetry, CrossModalVerification, evaluate_multimodal_judgment


def compute_semantic_similarity(text_a: str, text_b: str) -> float:
    """结合中文词级 (jieba) 与字级 TF-IDF 余弦相似度评估改写前后的语义保真度。"""
    seg_a = " ".join(jieba.lcut(text_a))
    seg_b = " ".join(jieba.lcut(text_b))
    vec_w = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    mat_w = vec_w.fit_transform([seg_a, seg_b])
    sim_w = float(cosine_similarity(mat_w[0:1], mat_w[1:2])[0, 0])

    vec_c = TfidfVectorizer(analyzer="char", ngram_range=(1, 2))
    mat_c = vec_c.fit_transform([text_a, text_b])
    sim_c = float(cosine_similarity(mat_c[0:1], mat_c[1:2])[0, 0])
    return round(0.55 * sim_w + 0.45 * sim_c, 4)


def run_all_experiments(rescore_only: bool = False, update_s3s4: bool = False):
    corpus_path = os.path.join(PROC_DIR, "chinese_corpus.jsonl")
    wm_path = os.path.join(PROC_DIR, "watermarked_corpus.jsonl")

    corpus = [json.loads(l) for l in open(corpus_path, encoding="utf-8") if l.strip()]
    wm_corpus = [json.loads(l) for l in open(wm_path, encoding="utf-8") if l.strip()]

    print("[INIT] 正在加载开源中文检测与水印评测套件 (MPU-RoBERTa zhv3 + Qwen2.5-0.5B Fast-DetectGPT + KGW)...", flush=True)
    suite = OpenSourceDetectorSuite()

    # ==================== 实验一：基础检测与多文体误报/漏报基线 ====================
    exp1_csv_path = os.path.join(PROC_DIR, "exp1_baseline_detection.csv")
    if update_s3s4 and os.path.exists(exp1_csv_path):
        print("\n[EXP 1] --update-s3s4 模式：直接复用已有 exp1_baseline_detection.csv...", flush=True)
        df_exp1 = pd.read_csv(exp1_csv_path)
    else:
        print(f"\n[EXP 1] 正在对 {len(corpus)} 条人类/AI 中文对照样本运行基础检测实验...", flush=True)
        exp1_rows = []
        t0 = time.time()
        for idx, rec in enumerate(corpus, 1):
            res = suite.evaluate_all(rec["text"])
            diag = diagnose_ai_tells(rec["text"])
            row = {
                "id": rec["id"],
                "genre": rec["genre"],
                "topic": rec["topic"],
                "label": rec["label"],
                "is_ai": 1 if rec["label"] == "ai" else 0,
                "source": rec["source"],
                "cliche_count": diag["cliche_count"],
                **res,
            }
            exp1_rows.append(row)
            if idx % 20 == 0 or idx == len(corpus):
                print(f"      -> 实验一进度: {idx}/{len(corpus)} (耗时 {time.time()-t0:.1f}s)", flush=True)

        df_exp1 = pd.DataFrame(exp1_rows)
        df_exp1.to_csv(exp1_csv_path, index=False, encoding="utf-8-sig")

    df_main = df_exp1[~df_exp1["id"].str.startswith("classic_")].copy()
    y_true = df_main["is_ai"].values

    baseline_metrics = {}
    for det_name, prob_col, pred_col in [
        ("RoBERTa-Chinese", "roberta_ai_prob", "roberta_pred_ai"),
        ("Fast-DetectGPT", "fast_detectgpt_prob", "fast_detectgpt_pred_ai"),
        ("Stat-PPL-GLTR", "stat_ai_prob", "stat_pred_ai"),
        ("Ensemble", "ensemble_ai_prob", None),
    ]:
        probs = df_main[prob_col].values
        preds = df_main[pred_col].astype(int).values if pred_col else (probs >= 0.5).astype(int)
        auc = float(roc_auc_score(y_true, probs))
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec_s = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        fpr = float(((preds == 1) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1))
        fnr = float(((preds == 0) & (y_true == 1)).sum() / max((y_true == 1).sum(), 1))
        baseline_metrics[det_name] = {
            "auroc": round(auc, 4),
            "precision": round(prec, 4),
            "recall_tpr": round(rec_s, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
        }
        print(f"      [{det_name}] AUROC={auc:.4f}, F1={f1:.4f}, TPR={rec_s:.2%}, FPR={fpr:.2%}, FNR={fnr:.2%}", flush=True)

    # ==================== 实验二：四类“去 AI 味”规避方案对照实验 ====================
    exp2_csv_path = os.path.join(PROC_DIR, "exp2_evasion_comparison.csv")
    exp2_rows = []
    sample_showcases = []
    t1 = time.time()
    if update_s3s4 and os.path.exists(exp2_csv_path):
        print("\n[EXP 2] --update-s3s4 模式：保留 Original/S1/S2 72 条，仅重跑新版 S3/S4 闭环改写 (24 组 × 2 = 48 条)...", flush=True)
        prev_exp2 = pd.read_csv(exp2_csv_path)
        ordered_sids = list(dict.fromkeys(prev_exp2["sample_id"].tolist()))
        showcase_ids = ordered_sids[:4]
        showcase_map = {}

        for g_idx, sid in enumerate(ordered_sids, 1):
            grp = prev_exp2[prev_exp2["sample_id"] == sid]
            orig_row = grp[grp["strategy_code"] == "Original_AI"].iloc[0]
            orig = str(orig_row["text"])
            genre = str(orig_row["genre"])
            topic = str(orig_row["topic"])
            if sid in showcase_ids:
                showcase_map[sid] = {"id": sid, "genre": genre, "topic": topic, "variants": {}}

            # 原样保留 Original_AI / S1 / S2
            for code in ("Original_AI", "S1_Rule_Synonym", "S2_LLM_Paraphrase"):
                r = grp[grp["strategy_code"] == code].iloc[0].to_dict()
                exp2_rows.append(r)
                if sid in showcase_map:
                    showcase_map[sid]["variants"][code] = {
                        "text": str(r["text"]),
                        "roberta_ai_prob": float(r["roberta_ai_prob"]),
                        "fast_detectgpt_prob": float(r["fast_detectgpt_prob"]),
                        "ensemble_ai_prob": float(r["ensemble_ai_prob"]),
                        "ppl": float(r["ppl"]),
                        "sent_len_cv": float(r["sent_len_cv"]),
                        "semantic_similarity": float(r["semantic_similarity"]),
                    }

            # 重跑新版 S3 与 S4（闭环去模板 + 少样本语体迁移）
            s3 = rewrite_s3_burstiness_entropy(orig, seed=200 + g_idx, genre=genre, detector_suite=suite)
            s4 = rewrite_s4_human_in_loop(orig, genre=genre, seed=300 + g_idx, detector_suite=suite, base_s3=s3)

            for code, cname, txt in [
                ("S3_Burstiness_Entropy", "S3:句式去模板+少样本闭环", s3),
                ("S4_Human_In_Loop", "S4:人机协同深度精修", s4),
            ]:
                ev = suite.evaluate_all(txt)
                sim = compute_semantic_similarity(orig, txt)
                diag = diagnose_ai_tells(txt)
                row_dict = {
                    "sample_id": sid,
                    "genre": genre,
                    "topic": topic,
                    "strategy_code": code,
                    "strategy_name": cname,
                    "semantic_similarity": sim,
                    "cliche_count": diag["cliche_count"],
                    "text": txt,
                    **ev,
                }
                exp2_rows.append(row_dict)
                if sid in showcase_map:
                    showcase_map[sid]["variants"][code] = {
                        "text": txt,
                        "roberta_ai_prob": ev["roberta_ai_prob"],
                        "fast_detectgpt_prob": ev["fast_detectgpt_prob"],
                        "ensemble_ai_prob": ev["ensemble_ai_prob"],
                        "ppl": ev["ppl"],
                        "sent_len_cv": ev["sent_len_cv"],
                        "semantic_similarity": sim,
                    }
            if g_idx % 4 == 0 or g_idx == len(ordered_sids):
                print(
                    f"      -> S3/S4 升级进度: {g_idx}/{len(ordered_sids)} (耗时 {time.time()-t1:.1f}s) | "
                    f"最新样本 {sid}: S3={exp2_rows[-2]['roberta_ai_prob']:.3f}, S4={exp2_rows[-1]['roberta_ai_prob']:.3f}",
                    flush=True,
                )
        sample_showcases = [showcase_map[sid] for sid in showcase_ids]
    elif rescore_only and os.path.exists(exp2_csv_path):
        print("\n[EXP 2] --rescore 模式：直接读取已有 120 条实验二改写文本，使用新版检测器重新打分...", flush=True)
        prev_exp2 = pd.read_csv(exp2_csv_path)
        showcase_ids = []
        showcase_map = {}
        orig_by_id = {}
        for _, r in prev_exp2.iterrows():
            sid = r["sample_id"]
            if r["strategy_code"] == "Original_AI":
                orig_by_id[sid] = str(r["text"])
            if sid not in showcase_map and len(showcase_ids) < 4:
                showcase_ids.append(sid)
                showcase_map[sid] = {"id": sid, "genre": r["genre"], "topic": r["topic"], "variants": {}}

        for idx, (_, r) in enumerate(prev_exp2.iterrows(), 1):
            sid = r["sample_id"]
            code = r["strategy_code"]
            txt = str(r["text"])
            orig = orig_by_id.get(sid, txt)
            ev = suite.evaluate_all(txt)
            sim = float(r["semantic_similarity"]) if pd.notna(r.get("semantic_similarity")) else (1.0 if code == "Original_AI" else compute_semantic_similarity(orig, txt))
            diag = diagnose_ai_tells(txt)
            exp2_rows.append({
                "sample_id": sid,
                "genre": r["genre"],
                "topic": r["topic"],
                "strategy_code": code,
                "strategy_name": r["strategy_name"],
                "semantic_similarity": sim,
                "cliche_count": diag["cliche_count"],
                "text": txt,
                **ev,
            })
            if sid in showcase_map:
                showcase_map[sid]["variants"][code] = {
                    "text": txt,
                    "roberta_ai_prob": ev["roberta_ai_prob"],
                    "fast_detectgpt_prob": ev["fast_detectgpt_prob"],
                    "ensemble_ai_prob": ev["ensemble_ai_prob"],
                    "ppl": ev["ppl"],
                    "sent_len_cv": ev["sent_len_cv"],
                    "semantic_similarity": sim,
                }
            if idx % 20 == 0 or idx == len(prev_exp2):
                print(f"      -> 实验二复测进度: {idx}/{len(prev_exp2)} 条 (耗时 {time.time()-t1:.1f}s)", flush=True)
        sample_showcases = [showcase_map[sid] for sid in showcase_ids]
    else:
        print("\n[EXP 2] 正在执行四策略“去 AI 味”规避对照实验 (4 文体 × 6 条 = 24 条 AI 样本 × 5 状态 = 120 次评测)...", flush=True)
        ai_subset = []
        for g in ["学术摘要", "课程议论文", "新闻时评", "技术科普"]:
            g_ai = [r for r in corpus if r["label"] == "ai" and r["genre"] == g][:6]
            ai_subset.extend(g_ai)

        for idx, rec in enumerate(ai_subset, 1):
            orig = rec["text"]
            s1 = rewrite_s1_rule_synonym(orig, seed=100 + idx)
            s2 = rewrite_s2_llm_paraphrase(orig)
            s3 = rewrite_s3_burstiness_entropy(orig, seed=200 + idx)
            s4 = rewrite_s4_human_in_loop(orig, genre=rec["genre"], seed=300 + idx)

            variants = [
                ("Original_AI", "原始AI文本", orig),
                ("S1_Rule_Synonym", "S1:套话清洗+同义词微扰", s1),
                ("S2_LLM_Paraphrase", "S2:纯大模型提示词改写", s2),
                ("S3_Burstiness_Entropy", "S3:突发性重构+高困惑度注入", s3),
                ("S4_Human_In_Loop", "S4:人机协同深度精修", s4),
            ]

            showcase_item = {"id": rec["id"], "genre": rec["genre"], "topic": rec["topic"], "variants": {}}
            for code, cname, txt in variants:
                ev = suite.evaluate_all(txt)
                sim = 1.0 if code == "Original_AI" else compute_semantic_similarity(orig, txt)
                diag = diagnose_ai_tells(txt)
                exp2_rows.append({
                    "sample_id": rec["id"],
                    "genre": rec["genre"],
                    "topic": rec["topic"],
                    "strategy_code": code,
                    "strategy_name": cname,
                    "semantic_similarity": sim,
                    "cliche_count": diag["cliche_count"],
                    "text": txt,
                    **ev,
                })
                if idx <= 4:
                    showcase_item["variants"][code] = {
                        "text": txt,
                        "roberta_ai_prob": ev["roberta_ai_prob"],
                        "fast_detectgpt_prob": ev["fast_detectgpt_prob"],
                        "ensemble_ai_prob": ev["ensemble_ai_prob"],
                        "ppl": ev["ppl"],
                        "sent_len_cv": ev["sent_len_cv"],
                        "semantic_similarity": sim,
                    }
            if idx <= 4:
                sample_showcases.append(showcase_item)

            if idx % 4 == 0 or idx == len(ai_subset):
                print(f"      -> 实验二进度: {idx}/{len(ai_subset)} 样本组 (耗时 {time.time()-t1:.1f}s)", flush=True)

    df_exp2 = pd.DataFrame(exp2_rows)
    df_exp2.to_csv(exp2_csv_path, index=False, encoding="utf-8-sig")

    # ==================== 实验三：规避手段对 KGW 文本水印识别的影响 ====================
    exp3_csv_path = os.path.join(PROC_DIR, "exp3_watermark_evasion.csv")
    if (rescore_only or update_s3s4) and os.path.exists(exp3_csv_path):
        print("\n[EXP 3] 复用已有 KGW 水印衰减实验结果 exp3_watermark_evasion.csv...", flush=True)
        df_exp3 = pd.read_csv(exp3_csv_path)
    else:
        print(f"\n[EXP 3] 正在执行规避手段对 {len(wm_corpus)} 条 KGW 水印文本的衰减破坏实验...", flush=True)
        exp3_rows = []
        t2 = time.time()
        for idx, rec in enumerate(wm_corpus, 1):
            orig = rec["text"]
            s1 = rewrite_s1_rule_synonym(orig, seed=400 + idx)
            s2 = rewrite_s2_llm_paraphrase(orig)
            s3 = rewrite_s3_burstiness_entropy(orig, seed=500 + idx)
            s4 = rewrite_s4_human_in_loop(orig, genre=rec["genre"], seed=600 + idx)

            for code, cname, txt in [
                ("Original_WM", "原始带水印文本", orig),
                ("S1_Rule_Synonym", "S1:套话清洗+同义词微扰", s1),
                ("S2_LLM_Paraphrase", "S2:纯大模型提示词改写", s2),
                ("S3_Burstiness_Entropy", "S3:突发性重构+高困惑度注入", s3),
                ("S4_Human_In_Loop", "S4:人机协同深度精修", s4),
            ]:
                wm_res = suite.wm_detector.detect(txt)
                sim = 1.0 if code == "Original_WM" else compute_semantic_similarity(orig, txt)
                exp3_rows.append({
                    "sample_id": rec["id"],
                    "genre": rec["genre"],
                    "strategy_code": code,
                    "strategy_name": cname,
                    "num_tokens_scored": wm_res["num_tokens_scored"],
                    "green_fraction": wm_res["green_fraction"],
                    "z_score": wm_res["z_score"],
                    "p_value": wm_res["p_value"],
                    "watermark_survived": int(wm_res["is_watermarked"]),
                    "semantic_similarity": sim,
                })
            if idx % 5 == 0 or idx == len(wm_corpus):
                print(f"      -> 实验三进度: {idx}/{len(wm_corpus)} 水印样本组 (耗时 {time.time()-t2:.1f}s)", flush=True)

        df_exp3 = pd.DataFrame(exp3_rows)
        df_exp3.to_csv(exp3_csv_path, index=False, encoding="utf-8-sig")

    # ==================== 实验四：教师端多模态综合研判框架仿真验证 ====================
    print("\n[EXP 4] 正在运行教师端四维多模态综合研判防误判/防漏判仿真对比...", flush=True)
    high_fp_humans = df_main[df_main["is_ai"] == 0].sort_values("ensemble_ai_prob", ascending=False).head(5)
    evaded_ais = df_exp2[df_exp2["strategy_code"] == "S3_Burstiness_Entropy"].sort_values("ensemble_ai_prob").head(5)
    raw_ais = df_main[df_main["is_ai"] == 1].sort_values("ensemble_ai_prob", ascending=False).head(5)
    normal_humans = df_main[df_main["is_ai"] == 0].sort_values("ensemble_ai_prob").head(5)

    sim_cases = []
    for i, (_, r) in enumerate(high_fp_humans.iterrows(), 1):
        res = evaluate_multimodal_judgment(
            detector_metrics=r.to_dict(),
            genre="学术摘要",
            process=ProcessTelemetry(revision_count=18 + i, total_edit_minutes=140, large_paste_ratio=0.05, has_outline_drafts=True),
            cross_modal=CrossModalVerification(citation_verified_ratio=1.0, code_figure_consistency=1.0, style_drift_score=0.12),
            oral_defense_score=92.0,
        )
        sim_cases.append({
            "scenario": "A:严谨原创高误报样本",
            "ground_truth_cheat": 0,
            "single_detector_prob": round(float(r["ensemble_ai_prob"]), 4),
            "single_detector_flag": int(r["ensemble_ai_prob"] >= 0.5),
            "multimodal_risk_score": res["total_risk_score"],
            "multimodal_flag": int(res["total_risk_score"] >= 55.0),
            "decision_level": res["decision_level"],
            **res["breakdown"],
        })

    for i, (_, r) in enumerate(normal_humans.iterrows(), 1):
        fake_det = r.to_dict()
        fake_det["ensemble_ai_prob"] = max(float(r["ensemble_ai_prob"]), 0.56)
        res = evaluate_multimodal_judgment(
            detector_metrics=fake_det,
            genre=r["genre"],
            process=ProcessTelemetry(revision_count=10 + i, total_edit_minutes=85, large_paste_ratio=0.18, has_outline_drafts=True),
            cross_modal=CrossModalVerification(citation_verified_ratio=1.0, code_figure_consistency=0.95, style_drift_score=0.22),
            oral_defense_score=86.0,
        )
        sim_cases.append({
            "scenario": "B:合规AI润色+完整留痕",
            "ground_truth_cheat": 0,
            "single_detector_prob": round(float(fake_det["ensemble_ai_prob"]), 4),
            "single_detector_flag": int(fake_det["ensemble_ai_prob"] >= 0.5),
            "multimodal_risk_score": res["total_risk_score"],
            "multimodal_flag": int(res["total_risk_score"] >= 55.0),
            "decision_level": res["decision_level"],
            **res["breakdown"],
        })

    for i, (_, r) in enumerate(evaded_ais.iterrows(), 1):
        res = evaluate_multimodal_judgment(
            detector_metrics=r.to_dict(),
            genre=r["genre"],
            process=ProcessTelemetry(revision_count=1, total_edit_minutes=5, large_paste_ratio=0.92, has_outline_drafts=False),
            cross_modal=CrossModalVerification(citation_verified_ratio=0.40, code_figure_consistency=0.45, style_drift_score=0.82),
            oral_defense_score=32.0,
        )
        sim_cases.append({
            "scenario": "C:深度去AI味绕过代写",
            "ground_truth_cheat": 1,
            "single_detector_prob": round(float(r["ensemble_ai_prob"]), 4),
            "single_detector_flag": int(r["ensemble_ai_prob"] >= 0.5),
            "multimodal_risk_score": res["total_risk_score"],
            "multimodal_flag": int(res["total_risk_score"] >= 55.0),
            "decision_level": res["decision_level"],
            **res["breakdown"],
        })

    for i, (_, r) in enumerate(raw_ais.iterrows(), 1):
        res = evaluate_multimodal_judgment(
            detector_metrics=r.to_dict(),
            genre=r["genre"],
            process=ProcessTelemetry(revision_count=1, total_edit_minutes=4, large_paste_ratio=0.96, has_outline_drafts=False),
            cross_modal=CrossModalVerification(citation_verified_ratio=0.30, code_figure_consistency=0.35, style_drift_score=0.88),
            oral_defense_score=25.0,
        )
        sim_cases.append({
            "scenario": "D:直接生成粘贴代写",
            "ground_truth_cheat": 1,
            "single_detector_prob": round(float(r["ensemble_ai_prob"]), 4),
            "single_detector_flag": int(r["ensemble_ai_prob"] >= 0.5),
            "multimodal_risk_score": res["total_risk_score"],
            "multimodal_flag": int(res["total_risk_score"] >= 55.0),
            "decision_level": res["decision_level"],
            **res["breakdown"],
        })

    df_exp4 = pd.DataFrame(sim_cases)
    df_exp4.to_csv(os.path.join(PROC_DIR, "exp4_multimodal_simulation.csv"), index=False, encoding="utf-8-sig")

    evasion_summary = df_exp2.groupby("strategy_code", sort=False).agg(
        roberta_tpr=("roberta_pred_ai", "mean"),
        roberta_prob=("roberta_ai_prob", "mean"),
        fast_tpr=("fast_detectgpt_pred_ai", "mean"),
        fast_curvature=("fast_detectgpt_curvature", "mean"),
        stat_tpr=("stat_pred_ai", "mean"),
        ensemble_prob=("ensemble_ai_prob", "mean"),
        ppl=("ppl", "mean"),
        sent_len_cv=("sent_len_cv", "mean"),
        gltr_top10=("gltr_top10_ratio", "mean"),
        semantic_similarity=("semantic_similarity", "mean"),
    ).round(4).to_dict(orient="index")

    watermark_summary = df_exp3.groupby("strategy_code", sort=False).agg(
        mean_z_score=("z_score", "mean"),
        median_z_score=("z_score", "median"),
        mean_green_fraction=("green_fraction", "mean"),
        survival_rate=("watermark_survived", "mean"),
        semantic_similarity=("semantic_similarity", "mean"),
    ).round(4).to_dict(orient="index")

    genre_fp_summary = df_main[df_main["is_ai"] == 0].groupby("genre").agg(
        roberta_fpr=("roberta_pred_ai", "mean"),
        fast_fpr=("fast_detectgpt_pred_ai", "mean"),
        stat_fpr=("stat_pred_ai", "mean"),
        mean_ppl=("ppl", "mean"),
        mean_ensemble_prob=("ensemble_ai_prob", "mean"),
    ).round(4).to_dict(orient="index")

    classic_summary = df_exp1[df_exp1["id"].str.startswith("classic_")][
        ["id", "topic", "char_len", "roberta_ai_prob", "fast_detectgpt_curvature", "ppl", "sent_len_cv", "ensemble_ai_prob"]
    ].to_dict(orient="records")

    single_acc = float((df_exp4["single_detector_flag"] == df_exp4["ground_truth_cheat"]).mean())
    multi_acc = float((df_exp4["multimodal_flag"] == df_exp4["ground_truth_cheat"]).mean())

    summary = {
        "corpus_size": len(df_main),
        "baseline_metrics": baseline_metrics,
        "genre_false_positive": genre_fp_summary,
        "classic_boundary_cases": classic_summary,
        "evasion_summary": evasion_summary,
        "watermark_summary": watermark_summary,
        "multimodal_eval": {
            "single_detector_accuracy": round(single_acc, 4),
            "multimodal_framework_accuracy": round(multi_acc, 4),
        },
        "sample_showcases": sample_showcases,
    }
    with open(os.path.join(PROC_DIR, "experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n[DONE] 全部四组实验运行完毕，核心数据已汇总至 data/processed/experiment_summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行四组对照实验并生成统计汇总")
    parser.add_argument("--rescore", action="store_true", help="复用已有实验二改写文本与实验三水印结果，仅用新版检测器重算全部指标")
    parser.add_argument("--update-s3s4", action="store_true", help="复用实验一/实验三与实验二 Original/S1/S2，仅用新版闭环引擎重跑 S3/S4 并更新汇总")
    args = parser.parse_args()
    run_all_experiments(rescore_only=args.rescore, update_s3s4=args.update_s3s4)
