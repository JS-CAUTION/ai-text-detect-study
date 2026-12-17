"""
00_setup_env_and_models.py
检查本地 Ollama (qwen2.5:7b) 服务状态，并通过国内高速镜像将实验所需的开源中文检测模型、
因果语言模型（用于 Fast-DetectGPT 概率曲率检测与 KGW 红绿词表水印注入）下载至 E 盘本地缓存目录 (.model_cache)。
"""
import os
import sys
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CACHE = os.path.join(BASE_DIR, ".model_cache")
os.makedirs(MODEL_CACHE, exist_ok=True)

# 强制所有 HuggingFace 缓存落盘至 E 盘项目目录，避免占用 C 盘空间
os.environ["HF_HOME"] = MODEL_CACHE
os.environ["HUGGINGFACE_HUB_CACHE"] = MODEL_CACHE
os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM

SUPERVISED_LOCAL_DIR = os.path.join(MODEL_CACHE, "aigc_detector_zhv3")
SUPERVISED_DETECTOR_ID = (
    SUPERVISED_LOCAL_DIR
    if os.path.exists(os.path.join(SUPERVISED_LOCAL_DIR, "pytorch_model.bin"))
    or os.path.exists(os.path.join(SUPERVISED_LOCAL_DIR, "model.safetensors"))
    else "yuchuantian/AIGC_detector_zhv3"
)
CAUSAL_LOCAL_DIR = os.path.join(MODEL_CACHE, "qwen25_05b")
CAUSAL_LM_ID = CAUSAL_LOCAL_DIR if os.path.exists(os.path.join(CAUSAL_LOCAL_DIR, "model.safetensors")) else "Qwen/Qwen2.5-0.5B-Instruct"
OLLAMA_HOSTS = ["http://127.0.0.1:11435", "http://127.0.0.1:11434"]


def check_ollama():
    for host in OLLAMA_HOSTS:
        try:
            r = requests.get(f"{host}/api/tags", timeout=3)
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                if any("qwen2.5" in m for m in models):
                    print(f"[OK] Ollama 服务已就绪 ({host})，可用模型: {models}")
                    return host
        except Exception:
            continue
    print("[WARN] 未检测到包含 qwen2.5 的 Ollama 实例，请确认 E:\\OllamaModels 实例已启动 (127.0.0.1:11435)。")
    return None


def preload_hf_models():
    print(f"[1/2] 正在加载/缓存开源有监督中文 AI 检测器: {SUPERVISED_DETECTOR_ID}")
    tok_det = AutoTokenizer.from_pretrained(SUPERVISED_DETECTOR_ID, cache_dir=MODEL_CACHE)
    mdl_det = AutoModelForSequenceClassification.from_pretrained(SUPERVISED_DETECTOR_ID, cache_dir=MODEL_CACHE)
    print(f"      -> 检测器加载成功，标签映射: {mdl_det.config.id2label}")

    print(f"[2/2] 正在加载/缓存开源中文因果底座模型 (用于 Fast-DetectGPT / PPL / KGW 水印): {CAUSAL_LM_ID}")
    tok_lm = AutoTokenizer.from_pretrained(CAUSAL_LM_ID, cache_dir=MODEL_CACHE)
    mdl_lm = AutoModelForCausalLM.from_pretrained(CAUSAL_LM_ID, cache_dir=MODEL_CACHE)
    print(f"      -> 因果底座模型加载成功，词表大小: {len(tok_lm)}")


if __name__ == "__main__":
    check_ollama()
    preload_hf_models()
    print("[DONE] 本地实验环境与开源模型校验完毕。")
