"""
detectors.py
集成三类典型开源中文 AI 文本检测方法：
1. 有监督预训练分类器：Hello-SimpleAI/chatgpt-detector-roberta-chinese (基于 HC3-Chinese 微调)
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

SUPERVISED_MODEL_ID = "Hello-SimpleAI/chatgpt-detector-roberta-chinese"
CAUSAL_LOCAL_DIR = os.path.join(MODEL_CACHE, "qwen25_05b")
CAUSAL_MODEL_ID = CAUSAL_LOCAL_DIR if os.path.exists(os.path.join(CAUSAL_LOCAL_DIR, "model.safetensors")) else "Qwen/Qwen2.5-0.5B-Instruct"


def split_chinese_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？；…])", text.strip())
    sents = [p.strip() for p in parts if len(p.strip()) >= 3]
    return sents if sents else [text.strip()]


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
        # Hello-SimpleAI 默认 0=Human, 1=ChatGPT
        return 1

    def score_roberta(self, text: str) -> float:
        if not text or not text.strip():
            return 0.0
        inputs = self.sup_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512, padding=True
        ).to(self.device)
        with torch.no_grad():
            logits = self.sup_model(**inputs).logits
            probs = F.softmax(logits, dim=-1)[0]
        return float(probs[self.ai_label_idx].item())

    def score_roberta_sentences(self, text: str) -> list[dict]:
        sents = split_chinese_sentences(text)
        if not sents:
            return []
        inputs = self.sup_tokenizer(
            sents, return_tensors="pt", truncation=True, max_length=256, padding=True
        ).to(self.device)
        with torch.no_grad():
            logits = self.sup_model(**inputs).logits
            probs = F.softmax(logits, dim=-1)[:, self.ai_label_idx].cpu().tolist()
        return [{"sentence": s, "ai_prob": round(float(p), 4)} for s, p in zip(sents, probs)]

    def score_causal_metrics(self, text: str) -> dict:
        """
        单次前向推理同时精确计算：
        - Perplexity (PPL): exp(-1/T * sum log p(x_t | x_<t))
        - Fast-DetectGPT 解析条件概率曲率 (Bao et al., ICLR 2024):
            d(x) = sum_t (log p(x_t|x_<t) - E_{v~p}[log p(v|x_<t)]) / sqrt(sum_t Var_{v~p}[log p(v|x_<t)])
        - GLTR Top-10 比例: 真实 Token 落入模型预测 Top-10 的比例 (越高越像 AI)
        - 句长突发性 (Sentence Length CV) 与句级困惑度突发性 (Sentence PPL Std)
        """
        enc = self.lm_tokenizer(text, return_tensors="pt", truncation=True, max_length=768).to(self.device)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 4:
            return {
                "ppl": 100.0,
                "fast_detectgpt_curvature": 0.0,
                "fast_detectgpt_prob": 0.5,
                "gltr_top10_ratio": 0.5,
                "sent_len_cv": 0.0,
                "sent_ppl_burstiness": 0.0,
                "stat_ai_prob": 0.5,
            }

        with torch.no_grad():
            logits = self.lm_model(input_ids=input_ids).logits[0, :-1, :]  # (T, V)
            labels = input_ids[0, 1:]  # (T,)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)

            # 观测 Token 对数似然
            token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)  # (T,)
            nll = -token_log_probs.mean().item()
            ppl = float(math.exp(min(nll, 12.0)))

            # Fast-DetectGPT 解析期望与方差
            expected_log_probs = (probs * log_probs).sum(dim=-1)  # mu_t = -H(p_t)
            var_log_probs = (probs * (log_probs - expected_log_probs.unsqueeze(-1)) ** 2).sum(dim=-1)
            numerator = (token_log_probs - expected_log_probs).sum().item()
            denominator = math.sqrt(max(var_log_probs.sum().item(), 1e-8))
            curvature = float(numerator / denominator)

            # 将曲率映射为 [0, 1] AI 概率 (经验校准：人类通常 curvature < 1.2，AI 通常 > 2.2)
            fast_prob = float(1.0 / (1.0 + math.exp(-(curvature - 1.65) * 1.25)))

            # GLTR: 观测 Token 的预测排名是否 <= 10
            target_logits = logits.gather(dim=-1, index=labels.unsqueeze(-1))
            ranks = (logits > target_logits).sum(dim=-1) + 1  # 1-indexed rank
            gltr_top10 = float((ranks <= 10).float().mean().item())

        # 句长突发性 (变异系数 CV = std / mean)
        sents = split_chinese_sentences(text)
        lens = [len(s) for s in sents]
        sent_len_cv = float(np.std(lens) / max(np.mean(lens), 1.0)) if len(lens) >= 2 else 0.0

        # 句级 PPL 波动度 (Burstiness)
        sent_ppls = []
        if len(sents) >= 2:
            for s in sents[:12]:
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
        ensemble_prob = round(
            0.45 * roberta_prob + 0.35 * causal_res["fast_detectgpt_prob"] + 0.20 * causal_res["stat_ai_prob"], 4
        )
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
