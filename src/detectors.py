"""
detectors.py
集成三类典型开源中文 AI 文本检测方法：
1. 有监督多尺度预训练分类器：yuchuantian/AIGC_detector_zhv3 (基于 chinese-roberta-wwm-ext 与 MPU 多尺度正无标签学习微调，支持 DeepSeek/Qwen/GPT-4 等现代中文大模型)
2. 零样本条件概率曲率检测：Fast-DetectGPT (Bao et al., ICLR 2024) 解析曲率统计量
3. 经典统计特征检测：困惑度 (Perplexity)、句际突发性 (Burstiness) 与 GLTR Top-10 词频占比
"""
import os
import re
import math
import numpy as np
import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CACHE = os.path.join(BASE_DIR, ".model_cache")
os.makedirs(MODEL_CACHE, exist_ok=True)
os.environ["HF_HOME"] = MODEL_CACHE
os.environ["HUGGINGFACE_HUB_CACHE"] = MODEL_CACHE
os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
from watermark import KGWWatermarkDetector

SUPERVISED_LOCAL_DIR = os.path.join(MODEL_CACHE, "aigc_detector_zhv3")
SUPERVISED_MODEL_ID = (
    SUPERVISED_LOCAL_DIR
    if os.path.exists(os.path.join(SUPERVISED_LOCAL_DIR, "pytorch_model.bin"))
    or os.path.exists(os.path.join(SUPERVISED_LOCAL_DIR, "model.safetensors"))
    else "yuchuantian/AIGC_detector_zhv3"
)
CAUSAL_LOCAL_DIR = os.path.join(MODEL_CACHE, "qwen25_05b")
CAUSAL_MODEL_ID = CAUSAL_LOCAL_DIR if os.path.exists(os.path.join(CAUSAL_LOCAL_DIR, "model.safetensors")) else "Qwen/Qwen2.5-0.5B-Instruct"


def is_heading_or_meta_line(line: str) -> bool:
    """识别 Markdown 标题、摘要/关键词标签及短小节标题行，避免送入 AI 正文改写或误检。"""
    s = line.strip()
    if not s:
        return True
    if re.match(r"^#{1,6}\s+", s):
        return True
    if re.match(r"^\*{0,2}(摘要|关键词|引言|结论|参考文献|Abstract|Keywords)[:：\s\*]*", s, re.I) and len(s) <= 80:
        return True
    if len(s) <= 42 and not re.search(r"[。！？；]$", s):
        return True
    return False


def split_chinese_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？；…\n])", text.strip())
    sents = [p.strip() for p in parts if len(p.strip()) >= 3]
    return sents if sents else [text.strip()]


def split_text_chunks(text: str, max_chars: int = 450) -> list[str]:
    """将长文本按自然段与句末标点切分为不超过 max_chars 的语义完整切片，避免编码器 512-token 截断。"""
    paragraphs = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    if not paragraphs:
        return []
    chunks, buf = [], ""
    for para in paragraphs:
        if len(para) <= max_chars:
            if len(buf) + len(para) + 1 <= max_chars:
                buf = f"{buf}\n{para}".strip() if buf else para
            else:
                if buf:
                    chunks.append(buf)
                buf = para
        else:
            if buf:
                chunks.append(buf)
                buf = ""
            for s in split_chinese_sentences(para):
                if len(buf) + len(s) <= max_chars:
                    buf = f"{buf}{s}" if buf else s
                else:
                    if buf:
                        chunks.append(buf)
                    buf = s[:max_chars]
    if buf:
        chunks.append(buf)
    return chunks


class OpenSourceDetectorSuite:
    """统一封装有监督分类器、Fast-DetectGPT 零样本曲率、PPL/Burstiness/GLTR 与 KGW 水印检测。"""

    def __init__(self, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 1. 有监督 RoBERTa 中文检测器
        try:
            self.sup_tokenizer = AutoTokenizer.from_pretrained(SUPERVISED_MODEL_ID, cache_dir=MODEL_CACHE, local_files_only=True)
            self.sup_model = AutoModelForSequenceClassification.from_pretrained(
                SUPERVISED_MODEL_ID, cache_dir=MODEL_CACHE, local_files_only=True
            ).to(self.device)
        except Exception:
            self.sup_tokenizer = AutoTokenizer.from_pretrained(SUPERVISED_MODEL_ID, cache_dir=MODEL_CACHE)
            self.sup_model = AutoModelForSequenceClassification.from_pretrained(
                SUPERVISED_MODEL_ID, cache_dir=MODEL_CACHE
            ).to(self.device)
        self.sup_model.eval()
        self.ai_label_idx = self._resolve_ai_label_idx(self.sup_model.config.id2label)

        # 2. 因果语言模型 (Fast-DetectGPT + PPL + GLTR + KGW 水印词表对齐)
        self.lm_tokenizer = AutoTokenizer.from_pretrained(CAUSAL_MODEL_ID, cache_dir=MODEL_CACHE)
        self.lm_model = AutoModelForCausalLM.from_pretrained(
            CAUSAL_MODEL_ID, cache_dir=MODEL_CACHE, dtype=torch.float32
        ).to(self.device)
        self.lm_model.eval()
        vocab_size = self.lm_model.get_output_embeddings().weight.shape[0]

        # 3. KGW 水印检测器
        self.wm_detector = KGWWatermarkDetector(tokenizer=self.lm_tokenizer, vocab_size=vocab_size)

    @staticmethod
    def _resolve_ai_label_idx(id2label: dict) -> int:
        for idx, name in id2label.items():
            low = str(name).lower()
            if any(k in low for k in ["chatgpt", "ai", "machine", "bot", "generated"]):
                return int(idx)
        # yuchuantian/AIGC_detector_zhv3 实测确认 LABEL_0=Human, LABEL_1=AI
        return 1

    def score_roberta(self, text: str) -> float:
        if not text or not text.strip():
            return 0.0
        chunks = split_text_chunks(text, max_chars=450)
        if not chunks:
            return 0.0
        all_probs, weights = [], []
        batch_size = 16
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            inputs = self.sup_tokenizer(
                batch, return_tensors="pt", truncation=True, max_length=512, padding=True
            ).to(self.device)
            with torch.no_grad():
                logits = self.sup_model(**inputs).logits
                probs = F.softmax(logits, dim=-1)[:, self.ai_label_idx].cpu().tolist()
            all_probs.extend(probs)
            weights.extend([max(len(c), 1) for c in batch])
        return float(sum(p * w for p, w in zip(all_probs, weights)) / max(sum(weights), 1))

    def score_roberta_sentences(self, text: str) -> list[dict]:
        sents = split_chinese_sentences(text)
        if not sents:
            return []
        results = []
        batch_size = 32
        for i in range(0, len(sents), batch_size):
            batch = sents[i : i + batch_size]
            inputs = self.sup_tokenizer(
                batch, return_tensors="pt", truncation=True, max_length=256, padding=True
            ).to(self.device)
            with torch.no_grad():
                logits = self.sup_model(**inputs).logits
                probs = F.softmax(logits, dim=-1)[:, self.ai_label_idx].cpu().tolist()
            for s, p in zip(batch, probs):
                results.append({"sentence": s, "ai_prob": round(float(p), 4)})
        return results

    def score_sentences_fused(self, text: str) -> list[dict]:
        """
        融合句级风险高亮：结合 RoBERTa 概率与因果语言模型单句统计特征（PPL / GLTR Top-10 / 曲率），
        解决仅靠 2023 年问答微调 RoBERTa 对现代 AI 学术论文长句严重漏报的问题；
        同时对标题/关键词行标记 is_heading=True（灰底保留，不参与正文判定）。
        """
        raw_lines = [ln.strip() for ln in re.split(r"\n+", text.strip()) if ln.strip()]
        if not raw_lines:
            return []

        items = []
        body_indices = []
        body_sents = []
        body_para_ids = []
        para_texts = []
        for ln in raw_lines:
            if is_heading_or_meta_line(ln):
                items.append({
                    "sentence": ln,
                    "ai_prob": 0.0,
                    "roberta_prob": 0.0,
                    "ppl": 0.0,
                    "is_heading": True,
                })
            else:
                pid = len(para_texts)
                para_texts.append(ln)
                for s in split_chinese_sentences(ln):
                    body_indices.append(len(items))
                    body_sents.append(s)
                    body_para_ids.append(pid)
                    items.append({
                        "sentence": s,
                        "ai_prob": 0.0,
                        "roberta_prob": 0.0,
                        "ppl": 0.0,
                        "is_heading": False,
                    })

        if not body_sents:
            return items

        # 1. 批量计算 RoBERTa 句级概率与所属自然段级概率（消除短句脱离上下文后的误标红）
        rob_probs = []
        for i in range(0, len(body_sents), 32):
            batch = body_sents[i : i + 32]
            inputs = self.sup_tokenizer(
                batch, return_tensors="pt", truncation=True, max_length=256, padding=True
            ).to(self.device)
            with torch.no_grad():
                logits = self.sup_model(**inputs).logits
                probs = F.softmax(logits, dim=-1)[:, self.ai_label_idx].cpu().tolist()
            rob_probs.extend(probs)

        para_probs = []
        for i in range(0, len(para_texts), 16):
            batch = para_texts[i : i + 16]
            inputs = self.sup_tokenizer(
                batch, return_tensors="pt", truncation=True, max_length=512, padding=True
            ).to(self.device)
            with torch.no_grad():
                logits = self.sup_model(**inputs).logits
                probs = F.softmax(logits, dim=-1)[:, self.ai_label_idx].cpu().tolist()
            para_probs.extend(probs)

        # 2. 单句因果语言模型统计特征（PPL + GLTR Top-10 + 局部曲率）
        for idx_pos, s, rp, pid in zip(body_indices, body_sents, rob_probs, body_para_ids):
            para_rp = float(para_probs[pid]) if pid < len(para_probs) else float(rp)
            ctx_rp = 0.58 * float(rp) + 0.42 * para_rp
            s_ids = self.lm_tokenizer(s, return_tensors="pt", truncation=True, max_length=256).to(self.device)["input_ids"]
            if s_ids.shape[1] >= 6:
                with torch.no_grad():
                    s_logits = self.lm_model(input_ids=s_ids).logits[0, :-1, :]
                    s_labels = s_ids[0, 1:]
                    s_lp = F.log_softmax(s_logits, dim=-1)
                    s_p = torch.exp(s_lp)
                    s_tlp = s_lp.gather(-1, s_labels.unsqueeze(-1)).squeeze(-1)

                    ppl = float(math.exp(min(-s_tlp.mean().item(), 10.0)))
                    exp_lp = (s_p * s_lp).sum(dim=-1)
                    var_lp = (s_p * (s_lp - exp_lp.unsqueeze(-1)) ** 2).sum(dim=-1)
                    curv = float((s_tlp - exp_lp).sum().item() / math.sqrt(max(var_lp.sum().item(), 1e-8)))

                    tgt = s_logits.gather(-1, s_labels.unsqueeze(-1))
                    ranks = (s_logits > tgt).sum(dim=-1) + 1
                    gltr10 = float((ranks <= 10).float().mean().item())

                ppl_prob = 1.0 / (1.0 + math.exp((ppl - 26.0) / 7.5))
                curv_prob = 1.0 / (1.0 + math.exp(-(curv - 1.2) * 1.15))
                stat_prob = 0.45 * ppl_prob + 0.35 * gltr10 + 0.20 * curv_prob
                fused = max(0.68 * ctx_rp + 0.32 * stat_prob, 0.96 * ctx_rp)
            else:
                ppl = 30.0
                fused = ctx_rp

            items[idx_pos]["roberta_prob"] = round(ctx_rp, 4)
            items[idx_pos]["ppl"] = round(ppl, 1)
            items[idx_pos]["ai_prob"] = round(min(max(fused, 0.0), 1.0), 4)

        return items

    def score_causal_metrics(self, text: str) -> dict:
        """
        基于长文本分窗汇总精确计算整篇指标（无长度截断）：
        - Perplexity (PPL): exp(-1/T * sum log p(x_t | x_<t))
        - Fast-DetectGPT 解析条件概率曲率 (Bao et al., ICLR 2024):
            d(x) = sum_t (log p(x_t|x_<t) - E_{v~p}[log p(v|x_<t)]) / sqrt(sum_t Var_{v~p}[log p(v|x_<t)])
        - GLTR Top-10 比例: 真实 Token 落入模型预测 Top-10 的比例 (越高越像 AI)
        - 句长突发性 (Sentence Length CV) 与句级困惑度突发性 (Sentence PPL Std)
        """
        enc = self.lm_tokenizer(text, return_tensors="pt", truncation=False)
        full_ids = enc["input_ids"]
        if full_ids.shape[1] < 4:
            return {
                "ppl": 100.0,
                "fast_detectgpt_curvature": 0.0,
                "fast_detectgpt_prob": 0.5,
                "gltr_top10_ratio": 0.5,
                "sent_len_cv": 0.0,
                "sent_ppl_burstiness": 0.0,
                "stat_ai_prob": 0.5,
            }

        win = 768
        total_tok = 0
        sum_nll = 0.0
        sum_num = 0.0
        sum_var = 0.0
        sum_top10 = 0

        for start in range(0, full_ids.shape[1] - 1, win):
            seg_ids = full_ids[:, start : start + win].to(self.device)
            if seg_ids.shape[1] < 2:
                continue
            with torch.no_grad():
                logits = self.lm_model(input_ids=seg_ids).logits[0, :-1, :]
                labels = seg_ids[0, 1:]
                log_probs = F.log_softmax(logits, dim=-1)
                probs = torch.exp(log_probs)

                token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
                expected_log_probs = (probs * log_probs).sum(dim=-1)
                var_log_probs = (probs * (log_probs - expected_log_probs.unsqueeze(-1)) ** 2).sum(dim=-1)

                t_len = int(labels.shape[0])
                total_tok += t_len
                sum_nll += float((-token_log_probs).sum().item())
                sum_num += float((token_log_probs - expected_log_probs).sum().item())
                sum_var += float(var_log_probs.sum().item())

                target_logits = logits.gather(dim=-1, index=labels.unsqueeze(-1))
                ranks = (logits > target_logits).sum(dim=-1) + 1
                sum_top10 += int((ranks <= 10).sum().item())

        nll = sum_nll / max(total_tok, 1)
        ppl = float(math.exp(min(nll, 12.0)))
        curvature = float(sum_num / math.sqrt(max(sum_var, 1e-8)))
        fast_prob = float(1.0 / (1.0 + math.exp(-(curvature - 1.65) * 1.25)))
        gltr_top10 = float(sum_top10 / max(total_tok, 1))

        # 句长突发性 (变异系数 CV = std / mean)
        sents = split_chinese_sentences(text)
        lens = [len(s) for s in sents]
        sent_len_cv = float(np.std(lens) / max(np.mean(lens), 1.0)) if len(lens) >= 2 else 0.0

        # 句级 PPL 波动度 (长文本均匀采样最多 20 句，兼顾整篇覆盖与速度)
        sent_ppls = []
        if len(sents) >= 2:
            if len(sents) > 20:
                idxs = np.linspace(0, len(sents) - 1, 20, dtype=int)
                sampled_sents = [sents[i] for i in idxs]
            else:
                sampled_sents = sents
            for s in sampled_sents:
                s_ids = self.lm_tokenizer(s, return_tensors="pt", truncation=True, max_length=192).to(self.device)["input_ids"]
                if s_ids.shape[1] >= 4:
                    with torch.no_grad():
                        s_logits = self.lm_model(input_ids=s_ids).logits[0, :-1, :]
                        s_lp = F.log_softmax(s_logits, dim=-1)
                        s_tlp = s_lp.gather(-1, s_ids[0, 1:].unsqueeze(-1)).squeeze(-1)
                        sent_ppls.append(math.exp(min(-s_tlp.mean().item(), 10.0)))
        sent_ppl_burstiness = float(np.std(sent_ppls) / max(np.mean(sent_ppls), 1.0)) if len(sent_ppls) >= 2 else 0.0

        # 经典统计检测器综合评分 (低 PPL + 高 GLTR Top10 + 低句长突发性 => 高 AI 概率)
        ppl_score = 1.0 / (1.0 + math.exp((ppl - 26.0) / 8.0))
        burst_penalty = max(0.0, min(1.0, 1.0 - sent_len_cv * 1.15))
        stat_ai_prob = float(0.45 * ppl_score + 0.35 * gltr_top10 + 0.20 * burst_penalty)

        return {
            "ppl": round(ppl, 2),
            "fast_detectgpt_curvature": round(curvature, 4),
            "fast_detectgpt_prob": round(fast_prob, 4),
            "gltr_top10_ratio": round(gltr_top10, 4),
            "sent_len_cv": round(sent_len_cv, 4),
            "sent_ppl_burstiness": round(sent_ppl_burstiness, 4),
            "stat_ai_prob": round(stat_ai_prob, 4),
        }

    def evaluate_all(self, text: str) -> dict:
        roberta_prob = self.score_roberta(text)
        causal_res = self.score_causal_metrics(text)
        wm_res = self.wm_detector.detect(text)
        base_ensemble = (
            0.60 * roberta_prob
            + 0.25 * causal_res["fast_detectgpt_prob"]
            + 0.15 * causal_res["stat_ai_prob"]
        )
        # 当多模型训练的新版有监督分类器给出高置信 AI 判定时，避免小参数跨族因果代理(0.5B)将其拉低至漏报区
        ensemble_prob = round(max(base_ensemble, 0.82 * roberta_prob), 4)
        return {
            "char_len": len(text.strip()),
            "roberta_ai_prob": round(roberta_prob, 4),
            "roberta_pred_ai": bool(roberta_prob >= 0.5),
            "fast_detectgpt_curvature": causal_res["fast_detectgpt_curvature"],
            "fast_detectgpt_prob": causal_res["fast_detectgpt_prob"],
            "fast_detectgpt_pred_ai": bool(causal_res["fast_detectgpt_prob"] >= 0.5),
            "ppl": causal_res["ppl"],
            "gltr_top10_ratio": causal_res["gltr_top10_ratio"],
            "sent_len_cv": causal_res["sent_len_cv"],
            "sent_ppl_burstiness": causal_res["sent_ppl_burstiness"],
            "stat_ai_prob": causal_res["stat_ai_prob"],
            "stat_pred_ai": bool(causal_res["stat_ai_prob"] >= 0.5),
            "ensemble_ai_prob": ensemble_prob,
            "watermark_z_score": wm_res["z_score"],
            "watermark_green_fraction": wm_res["green_fraction"],
            "watermark_detected": wm_res["is_watermarked"],
        }
