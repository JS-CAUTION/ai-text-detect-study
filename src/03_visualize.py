"""
03_visualize.py
基于四组真实对照实验数据，生成 6 张 300 DPI 学术报告级高清中文可视化图表（保存至 figures/ 目录）。
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def plot_fig1_roc_and_metrics(df_exp1, summary):
    df_main = df_exp1[~df_exp1["id"].str.startswith("classic_")].copy()
    y_true = df_main["is_ai"].values

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    ax = axes[0]
    curves = [
        ("MPU-RoBERTa zhv3 (有监督)", "roberta_ai_prob", "#2B5B84", "-"),
        ("Fast-DetectGPT (零样本曲率)", "fast_detectgpt_prob", "#E06D53", "--"),
        ("PPL+Burstiness+GLTR (统计法)", "stat_ai_prob", "#3B9A9C", "-."),
        ("多检测器加权融合", "ensemble_ai_prob", "#7D5BA6", ":"),
    ]
    for label, col, color, ls in curves:
        fpr, tpr, _ = roc_curve(y_true, df_main[col].values)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.3, label=f"{label} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.35, linewidth=1.2, label="随机基线 (AUC=0.500)")
    ax.set_xlabel("假阳性率 / 误报率 (FPR)", fontsize=10.5)
    ax.set_ylabel("真阳性率 / 检出率 (TPR)", fontsize=10.5)
    ax.set_title("(a) 三类开源中文 AI 检测器 ROC 曲线对比", fontsize=11.8, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.35)

    ax2 = axes[1]
    bm = summary["baseline_metrics"]
    names = ["RoBERTa-Chinese", "Fast-DetectGPT", "Stat-PPL-GLTR", "Ensemble"]
    cn_names = ["MPU-RoBERTa\n(zhv3 有监督)", "Fast-DetectGPT\n(条件概率曲率)", "PPL+GLTR\n(统计特征)", "多检测器\n融合基线"]
    x = np.arange(len(names))
    w = 0.24
    f1s = [bm[n]["f1"] * 100 for n in names]
    fprs = [bm[n]["fpr"] * 100 for n in names]
    fnrs = [bm[n]["fnr"] * 100 for n in names]

    b1 = ax2.bar(x - w, f1s, width=w, color="#2B5B84", label="F1 分数 (%)")
    b2 = ax2.bar(x, fprs, width=w, color="#E06D53", label="误报率 FPR (%)")
    b3 = ax2.bar(x + w, fnrs, width=w, color="#F2B134", label="漏报率 FNR (%)")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cn_names, fontsize=9.8)
    ax2.set_ylabel("百分比 (%)", fontsize=10.5)
    ax2.set_ylim(0, 124)
    ax2.set_title("(b) 基础检测性能与误报/漏报缺陷对比", fontsize=11.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_detector_roc_and_metrics.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig2_genre_false_positive(df_exp1):
    df_h = df_exp1[(df_exp1["is_ai"] == 0) & (~df_exp1["id"].str.startswith("classic_"))].copy()
    genres = ["学术摘要", "课程议论文", "新闻时评", "技术科普"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    ax = axes[0]
    sns.boxplot(data=df_h, x="genre", y="ensemble_ai_prob", order=genres, hue="genre", legend=False, ax=ax, palette=["#E06D53", "#F2B134", "#3B9A9C", "#2B5B84"], width=0.52)
    sns.stripplot(data=df_h, x="genre", y="ensemble_ai_prob", order=genres, ax=ax, color="#222222", alpha=0.65, size=5)
    ax.axhline(0.5, color="#C0392B", linestyle="--", linewidth=1.6, label="AI 判定阈值 (0.50)")
    ax.set_xlabel("中文写作场景 / 文体", fontsize=10.5)
    ax.set_ylabel("融合检测器判为 AI 的概率", fontsize=10.5)
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("(a) 人类原创文本在四类中文文体中的 AI 概率分布", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=9.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    mat = pd.DataFrame(index=genres, columns=["MPU-RoBERTa(zhv3)", "Fast-DetectGPT", "PPL+GLTR统计法"], dtype=float)
    for g in genres:
        sub = df_h[df_h["genre"] == g]
        mat.loc[g, "MPU-RoBERTa(zhv3)"] = sub["roberta_pred_ai"].mean() * 100
        mat.loc[g, "Fast-DetectGPT"] = sub["fast_detectgpt_pred_ai"].mean() * 100
        mat.loc[g, "PPL+GLTR统计法"] = sub["stat_pred_ai"].mean() * 100

    sns.heatmap(mat, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=100, ax=ax2, cbar_kws={"label": "人类文本误报率 FPR (%)"})
    ax2.set_title("(b) 多文体 × 多检测器人类文本误报率热力图 (%)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylabel("")
    ax2.tick_params(axis="x", labelsize=9.8)
    ax2.tick_params(axis="y", labelsize=10.2, rotation=0)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_genre_false_positive_analysis.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig3_evasion_comparison(df_exp2):
    order = ["Original_AI", "S1_Rule_Synonym", "S2_LLM_Paraphrase", "S3_Burstiness_Entropy", "S4_Human_In_Loop"]
    labels = ["原始 AI\n文本", "S1: 套话清洗\n+同义词微扰", "S2: 纯大模型\n提示词改写", "S3: 突发性重构\n+高困惑度注入", "S4: 人机协同\n深度精修"]
    agg = df_exp2.groupby("strategy_code").agg(
        rob_tpr=("roberta_pred_ai", "mean"),
        fast_tpr=("fast_detectgpt_pred_ai", "mean"),
        stat_tpr=("stat_pred_ai", "mean"),
        ens_prob=("ensemble_ai_prob", "mean"),
        rob_prob=("roberta_ai_prob", "mean"),
        fast_prob=("fast_detectgpt_prob", "mean"),
    ).loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))

    ax = axes[0]
    x = np.arange(len(order))
    w = 0.25
    b1 = ax.bar(x - w, agg["rob_tpr"] * 100, width=w, color="#2B5B84", label="MPU-RoBERTa(zhv3) 检出率")
    b2 = ax.bar(x, agg["fast_tpr"] * 100, width=w, color="#E06D53", label="Fast-DetectGPT 检出率")
    b3 = ax.bar(x + w, agg["stat_tpr"] * 100, width=w, color="#3B9A9C", label="PPL+GLTR 统计检出率")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("AI 检测器检出率 TPR (%)", fontsize=10.5)
    ax.set_ylim(0, 118)
    ax.set_title("(a) 四类“去 AI 味”策略对检出率 (TPR) 的压降效果", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    ax2.plot(x, agg["rob_prob"] * 100, marker="o", linewidth=2.3, color="#2B5B84", label="MPU-RoBERTa(zhv3) 平均概率")
    ax2.plot(x, agg["fast_prob"] * 100, marker="s", linewidth=2.3, color="#E06D53", label="Fast-DetectGPT 平均概率")
    ax2.plot(x, agg["ens_prob"] * 100, marker="^", linewidth=2.6, linestyle="--", color="#7D5BA6", label="融合平均 AI 概率")
    ax2.axhline(50, color="#C0392B", linestyle=":", linewidth=1.6, label="50% 分类判定警戒线")
    for xi, val in zip(x, agg["ens_prob"] * 100):
        ax2.annotate(f"{val:.1f}%", (xi, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold", color="#5B3A82")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("平均 AI 置信概率 (%)", fontsize=10.5)
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) 递进式改写策略下的平均 AI 概率衰减轨迹", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_evasion_strategies_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig4_watermark_degradation(df_exp3):
    order = ["Original_WM", "S1_Rule_Synonym", "S2_LLM_Paraphrase", "S3_Burstiness_Entropy", "S4_Human_In_Loop"]
    labels = ["原始带水印\n文本", "S1: 套话清洗\n+同义词微扰", "S2: 纯大模型\n提示词改写", "S3: 突发性重构\n+高困惑度注入", "S4: 人机协同\n深度精修"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3))

    ax = axes[0]
    sns.boxplot(data=df_exp3, x="strategy_code", y="z_score", order=order, hue="strategy_code", legend=False, ax=ax, palette=["#2B5B84", "#F2B134", "#3B9A9C", "#E06D53", "#7D5BA6"], width=0.52)
    sns.stripplot(data=df_exp3, x="strategy_code", y="z_score", order=order, ax=ax, color="#1F1F1F", alpha=0.55, size=4.5)
    ax.axhline(4.0, color="#C0392B", linestyle="--", linewidth=1.8, label="水印检出红线 (z = 4.0, p < 3.2e-5)")
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_xlabel("")
    ax.set_ylabel("KGW 水印统计量 z-score", fontsize=10.5)
    ax.set_title("(a) 各类改写手段对 KGW 文本水印 z-score 的破坏分布", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    agg = df_exp3.groupby("strategy_code").agg(
        green_pct=("green_fraction", "mean"),
        surv_pct=("watermark_survived", "mean"),
    ).loc[order]
    x = np.arange(len(order))
    bars = ax2.bar(x, agg["surv_pct"] * 100, width=0.48, color="#2B5B84", alpha=0.88, label="水印有效检出率 (z≥4.0, %)")
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#2B5B84")

    ax2_r = ax2.twinx()
    ax2_r.plot(x, agg["green_pct"] * 100, color="#E06D53", marker="D", linewidth=2.4, markersize=7, label="绿名单 Token 占比 (%)")
    ax2_r.axhline(25.0, color="#E06D53", linestyle="--", alpha=0.6, linewidth=1.3, label="无水印随机期望 (γ=25%)")
    for xi, val in zip(x, agg["green_pct"] * 100):
        ax2_r.annotate(f"{val:.1f}%", (xi, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.8, color="#C0392B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("水印存活检出率 (%)", fontsize=10.2, color="#2B5B84")
    ax2.set_ylim(0, 118)
    ax2_r.set_ylabel("绿名单 Token 占比 (%)", fontsize=10.2, color="#E06D53")
    ax2_r.set_ylim(15, 75)
    ax2.set_title("(b) 水印存活率与绿名单比例退化至随机期望过程", fontsize=11.5, fontweight="bold", pad=10)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_watermark_zscore_degradation.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig5_feature_space_and_tradeoff(df_exp1, df_exp2):
    df_h = df_exp1[(df_exp1["is_ai"] == 0) & (~df_exp1["id"].str.startswith("classic_"))]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3))

    ax = axes[0]
    ax.scatter(df_h["ppl"].clip(upper=90), df_h["sent_len_cv"], c="#4E9F3D", alpha=0.55, s=42, marker="o", label="真实人类样本")
    orig_ai = df_exp2[df_exp2["strategy_code"] == "Original_AI"]
    s2_ai = df_exp2[df_exp2["strategy_code"] == "S2_LLM_Paraphrase"]
    s3_ai = df_exp2[df_exp2["strategy_code"] == "S3_Burstiness_Entropy"]

    ax.scatter(orig_ai["ppl"].clip(upper=90), orig_ai["sent_len_cv"], c="#C0392B", alpha=0.65, s=46, marker="x", label="原始 AI 样本")
    ax.scatter(s3_ai["ppl"].clip(upper=90), s3_ai["sent_len_cv"], c="#7D5BA6", alpha=0.72, s=48, marker="^", label="S3 突发性+高困惑度改写")

    pts = [
        (orig_ai["ppl"].clip(upper=90).mean(), orig_ai["sent_len_cv"].mean(), "原始AI质心"),
        (s2_ai["ppl"].clip(upper=90).mean(), s2_ai["sent_len_cv"].mean(), "S2质心"),
        (s3_ai["ppl"].clip(upper=90).mean(), s3_ai["sent_len_cv"].mean(), "S3质心"),
    ]
    for i in range(len(pts) - 1):
        ax.annotate(
            "", xy=(pts[i + 1][0], pts[i + 1][1]), xytext=(pts[i][0], pts[i][1]),
            arrowprops=dict(arrowstyle="->", color="#222222", lw=2.2)
        )
    for px, py, tag in pts:
        ax.scatter([px], [py], c="#111111", s=85, zorder=5)
        ax.text(px + 1.2, py + 0.015, tag, fontsize=8.8, fontweight="bold", color="#111111")

    ax.set_xlabel("语言模型困惑度 Perplexity (PPL，截断上限90)", fontsize=10.2)
    ax.set_ylabel("句长突发性 Burstiness (句长变异系数 CV)", fontsize=10.2)
    ax.set_title("(a) 文本统计特征空间迁移：AI 样本经改写向人类区漂移", fontsize=11.3, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.8)
    ax.grid(True, linestyle="--", alpha=0.35)

    ax2 = axes[1]
    order = ["Original_AI", "S1_Rule_Synonym", "S2_LLM_Paraphrase", "S3_Burstiness_Entropy", "S4_Human_In_Loop"]
    cnames = ["原始AI", "S1规则微扰", "S2纯提示词", "S3突发+高熵", "S4人机协同"]
    agg = df_exp2.groupby("strategy_code").agg(
        evasion_rate=("ensemble_ai_prob", lambda s: (s < 0.5).mean() * 100),
        sim=("semantic_similarity", "mean"),
    ).loc[order]

    colors = ["#95A5A6", "#F2B134", "#3B9A9C", "#E06D53", "#7D5BA6"]
    for i, (code, cname) in enumerate(zip(order, cnames)):
        x_val = agg.loc[code, "sim"] * 100
        y_val = agg.loc[code, "evasion_rate"]
        ax2.scatter([x_val], [y_val], s=190, color=colors[i], edgecolors="#222222", linewidth=1.2, zorder=5)
        offset_x = -26 if x_val > 85 else 8
        ax2.annotate(f"{cname}\n(保真{x_val:.1f}%, 绕过{y_val:.0f}%)", (x_val, y_val), textcoords="offset points", xytext=(offset_x, 8), fontsize=8.6, fontweight="bold")

    ax2.plot(agg["sim"] * 100, agg["evasion_rate"], linestyle="--", color="#666666", alpha=0.6)
    ax2.set_xlabel("改写前后语义保真度（词+字级 TF-IDF 余弦相似度, %）", fontsize=10.2)
    ax2.set_ylabel("综合检测器规避成功率（融合AI概率 < 50%, %）", fontsize=10.2)
    ax2.set_xlim(20, 108)
    ax2.set_ylim(-8, 115)
    ax2.set_title("(b) “去 AI 味”改写强度：语义保真度 vs 规避成功率权衡", fontsize=11.3, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_ppl_burstiness_tradeoff.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig6_multimodal_judgment(df_exp4):
    scenarios = [
        "A:严谨原创高误报样本",
        "B:合规AI润色+完整留痕",
        "C:深度去AI味绕过代写",
        "D:直接生成粘贴代写",
    ]
    short_labels = ["场景A\n严谨原创\n(文本高误报)", "场景B\n合规润色\n(完整过程留痕)", "场景C\n深度去AI味\n(绕过代写)", "场景D\n直接粘贴\n(原始代写)"]

    agg = df_exp4.groupby("scenario").agg({
        "文本检测校准信号 (上限25)": "mean",
        "写作过程留痕风险 (上限30)": "mean",
        "跨模态与引用核验 (上限20)": "mean",
        "文风基线与答辩核验 (上限25)": "mean",
        "single_detector_prob": "mean",
        "single_detector_flag": "mean",
        "multimodal_flag": "mean",
        "ground_truth_cheat": "mean",
    }).loc[scenarios]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.3, 1]})

    ax = axes[0]
    x = np.arange(len(scenarios))
    cols = [
        ("文本检测校准信号 (上限25)", "#2B5B84"),
        ("写作过程留痕风险 (上限30)", "#E06D53"),
        ("跨模态与引用核验 (上限20)", "#F2B134"),
        ("文风基线与答辩核验 (上限25)", "#7D5BA6"),
    ]
    bottom = np.zeros(len(scenarios))
    for col_name, color in cols:
        vals = agg[col_name].values
        ax.bar(x, vals, bottom=bottom, width=0.52, color=color, label=col_name)
        bottom += vals

    ax.axhline(55, color="#C0392B", linestyle="--", linewidth=1.8, label="多模态复核/质询警戒线 (55分)")
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + 2.0, f"总风险 {tot:.1f}分", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.2)
    ax.set_ylabel("综合研判风险评分 (0~100分)", fontsize=10.5)
    ax.set_ylim(0, 112)
    ax.set_title("(a) 教师端四维多模态研判模型在不同场景的风险拆解", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    single_acc = (df_exp4["single_detector_flag"] == df_exp4["ground_truth_cheat"]).mean() * 100
    multi_acc = (df_exp4["multimodal_flag"] == df_exp4["ground_truth_cheat"]).mean() * 100
    single_fp = df_exp4[df_exp4["ground_truth_cheat"] == 0]["single_detector_flag"].mean() * 100
    multi_fp = df_exp4[df_exp4["ground_truth_cheat"] == 0]["multimodal_flag"].mean() * 100
    single_fn = (1 - df_exp4[df_exp4["ground_truth_cheat"] == 1]["single_detector_flag"].mean()) * 100
    multi_fn = (1 - df_exp4[df_exp4["ground_truth_cheat"] == 1]["multimodal_flag"].mean()) * 100

    metrics_x = np.arange(3)
    w = 0.32
    b1 = ax2.bar(metrics_x - w / 2, [single_acc, single_fp, single_fn], width=w, color="#E06D53", label="仅凭单一文本 AI 检测器")
    b2 = ax2.bar(metrics_x + w / 2, [multi_acc, multi_fp, multi_fn], width=w, color="#2B5B84", label="教师端四维多模态综合研判")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(metrics_x)
    ax2.set_xticklabels(["综合研判准确率\n(越高越好)", "冤枉原创误判率\n(越低越好)", "漏放代写漏判率\n(越低越好)"], fontsize=9.3)
    ax2.set_ylabel("百分比 (%)", fontsize=10.5)
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) 单一检测一刀切 vs 多模态综合研判效果对比", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_multimodal_judgment_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    df_exp1 = pd.read_csv(os.path.join(PROC_DIR, "exp1_baseline_detection.csv"))
    df_exp2 = pd.read_csv(os.path.join(PROC_DIR, "exp2_evasion_comparison.csv"))
    df_exp3 = pd.read_csv(os.path.join(PROC_DIR, "exp3_watermark_evasion.csv"))
    df_exp4 = pd.read_csv(os.path.join(PROC_DIR, "exp4_multimodal_simulation.csv"))
    summary = json.load(open(os.path.join(PROC_DIR, "experiment_summary.json"), encoding="utf-8"))

    plot_fig1_roc_and_metrics(df_exp1, summary)
    plot_fig2_genre_false_positive(df_exp1)
    plot_fig3_evasion_comparison(df_exp2)
    plot_fig4_watermark_degradation(df_exp3)
    plot_fig5_feature_space_and_tradeoff(df_exp1, df_exp2)
    plot_fig6_multimodal_judgment(df_exp4)
    print(f"[DONE] 6 张 300 DPI 中文高清图表已全部生成至 {FIG_DIR}")


if __name__ == "__main__":
    main()
