"""
watermark.py
基于 Kirchenbauer et al. (ICML 2023) "A Watermark for Large Language Models" (KGW 算法)
实现中文因果语言模型的红绿词表软水印注入 (LogitsProcessor) 与统计 z-score 检测器。
"""
import math
import hashlib
import torch
from scipy.stats import norm
from transformers import LogitsProcessor, LogitsProcessorList


class KGWWatermarkLogitsProcessor(LogitsProcessor):
    """
    KGW 软水印处理器：
    利用前序 context_width 个 Token 的哈希值作为伪随机种子，将词表划分为比例为 gamma 的“绿名单”
    与 (1 - gamma) 的“红名单”，在采样前对绿名单 Token 的 logits 增加偏置 delta。
    """
    def __init__(self, vocab_size: int, gamma: float = 0.25, delta: float = 2.5, hash_key: int = 15485863):
        self.vocab_size = vocab_size
        self.gamma = gamma
        self.delta = delta
        self.hash_key = hash_key
        self.green_size = int(vocab_size * gamma)
        self._cache = {}

    def _get_greenlist_ids(self, prev_token_id: int, device: torch.device) -> torch.Tensor:
        if prev_token_id not in self._cache:
            seed = (prev_token_id * self.hash_key) % (2**31 - 1)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))
            perm = torch.randperm(self.vocab_size, generator=gen)
            self._cache[prev_token_id] = perm[:self.green_size]
            if len(self._cache) > 2048:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[prev_token_id].to(device)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for b_idx in range(input_ids.shape[0]):
            prev_tok = int(input_ids[b_idx, -1].item()) if input_ids.shape[1] > 0 else 0
            green_ids = self._get_greenlist_ids(prev_tok, scores.device)
            scores[b_idx, green_ids] = scores[b_idx, green_ids] + self.delta
        return scores


class KGWWatermarkDetector:
    """
    KGW 水印统计检验器：
    给定待测文本，统计落入绿名单的 Token 数量 |S|_G，计算单侧标准正态统计量：
        z = (|S|_G - gamma * T) / sqrt(T * gamma * (1 - gamma))
    通常当 z >= 4.0 (对应误报率 p < 3.17e-5) 时判定存在统计显著的大模型水印。
    """
    def __init__(self, tokenizer, vocab_size: int = None, gamma: float = 0.25, hash_key: int = 15485863, z_threshold: float = 4.0):
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size or len(tokenizer)
        self.gamma = gamma
        self.hash_key = hash_key
        self.z_threshold = z_threshold
        self.green_size = int(self.vocab_size * gamma)
        self._cache = {}

    def _is_green(self, prev_tok: int, curr_tok: int) -> bool:
        if prev_tok not in self._cache:
            seed = (prev_tok * self.hash_key) % (2**31 - 1)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))
            perm = torch.randperm(self.vocab_size, generator=gen)
            self._cache[prev_tok] = set(perm[:self.green_size].tolist())
            if len(self._cache) > 4096:
                self._cache.pop(next(iter(self._cache)))
        return curr_tok in self._cache[prev_tok]

    def detect(self, text: str) -> dict:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) < 6:
            return {
                "num_tokens_scored": 0,
                "green_tokens": 0,
                "green_fraction": 0.0,
                "z_score": 0.0,
                "p_value": 1.0,
                "is_watermarked": False,
            }
        T = len(token_ids) - 1
        green_cnt = 0
        token_flags = []
        for i in range(1, len(token_ids)):
            flag = self._is_green(token_ids[i - 1], token_ids[i])
            if flag:
                green_cnt += 1
            token_flags.append(flag)

        expected = self.gamma * T
        std = math.sqrt(T * self.gamma * (1.0 - self.gamma))
        z_score = (green_cnt - expected) / max(std, 1e-8)
        p_val = float(norm.sf(z_score))
        return {
            "num_tokens_scored": T,
            "green_tokens": green_cnt,
            "green_fraction": round(green_cnt / T, 4),
            "z_score": round(z_score, 4),
            "p_value": p_val,
            "is_watermarked": bool(z_score >= self.z_threshold),
        }


def generate_with_kgw_watermark(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 340,
    gamma: float = 0.25,
    delta: float = 2.5,
    temperature: float = 0.8,
) -> str:
    """使用因果语言模型配合 KGW LogitsProcessor 生成嵌入红绿词表水印的中文文本。"""
    messages = [
        {"role": "system", "content": "你是一位严谨的中文作者，请直接围绕题目撰写一段300字左右的连贯正文，不要使用标题或列表符号。"},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text_input = prompt

    inputs = tokenizer(text_input, return_tensors="pt").to(model.device)
    vocab_size = model.get_output_embeddings().weight.shape[0]
    wm_proc = KGWWatermarkLogitsProcessor(vocab_size=vocab_size, gamma=gamma, delta=delta)

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min(140, max_new_tokens - 20),
            do_sample=True,
            temperature=temperature,
            top_p=0.92,
            repetition_penalty=1.08,
            logits_processor=LogitsProcessorList([wm_proc]),
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    text_out = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text_out
