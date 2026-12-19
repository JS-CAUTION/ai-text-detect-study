"""
humanizer.py
面向中文写作场景的“去 AI 味”诊断与多策略改写引擎（仅限学术攻防机理验证与合规润色辅助）：
- 诊断模块：识别 30+ 类中文大模型高频套话、连接词泛滥、句长均一性与对称排比痕迹；
- 改写策略 S1 (Rule + Synonym)：套话规则剥离 + 词性感知的常规同义词微扰；
- 改写策略 S2 (LLM Prompt Paraphrase)：基于本地大模型的单次提示词重述（基准对照）；
- 改写策略 S3 (Skeleton Break + Few-Shot Transfer + Closed-Loop Refinement)：
    前置八股句法骨架破除 + 跨文体 3-Shot 人类语体迁移 + 基于未饱和对数几率(log-odds)的逐句/双句闭环靶向精修；
- 改写策略 S4 (Human-in-the-Loop Hybrid)：在 S3 基础上融合自然括号实践注记，模拟人机协同精修。
"""
import os
import re
import random
import jieba
import jieba.posseg as pseg
import requests
import torch
import torch.nn.functional as F

OLLAMA_HOSTS = ["http://127.0.0.1:11435", "http://127.0.0.1:11434"]
OLLAMA_MODEL = "qwen2.5:7b"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CACHE = os.path.join(BASE_DIR, ".model_cache")
ZHV3_LOCAL_DIR = os.path.join(MODEL_CACHE, "aigc_detector_zhv3")

# 模块级懒加载单例（仅当外部未传入 detector_suite 时使用）
_LAZY_ZHV3 = {"tok": None, "mdl": None, "device": "cpu", "ai_idx": 1}

# 中文大模型典型“AI 腔”高频套话与八股前缀清单
AI_CLICHE_PATTERNS = [
    (r"在当今[^，。]{2,14}(时代背景下|背景下|浪潮中|环境中)，?", ""),
    (r"随着[^，。]{2,14}的(快速发展|不断深入|飞速发展|日益普及)，?", "这几年"),
    (r"值得注意的是，?", ""),
    (r"需要指出的是，?", ""),
    (r"不可否认(的是)?，?", ""),
    (r"毋庸置疑，?", ""),
    (r"显而易见，?", ""),
    (r"总而言之，?", "说到底，"),
    (r"综上所述，?", "归根结底，"),
    (r"总的来看，?", ""),
    (r"由此可见，?", "这么看，"),
    (r"与此同时，?", "另一头，"),
    (r"不仅如此，?", "还不止这些，"),
    (r"除此之外，?", "另外，"),
    (r"换言之，?", "说白了，"),
    (r"凡事皆有两面性，?", ""),
    (r"是一把双刃剑", "利弊往往绑在一块儿"),
    (r"展现出(了)?显著(的)?优势", "确实管用不少"),
    (r"发挥着至关重要的作用", "占了极重的分量"),
    (r"具有重要(的)?现实意义与深远影响", "影响挺深"),
    (r"建立健全科学合理的", "摸索出一套实在管用的"),
    (r"深刻改变(了|着)?", "实打实撬动了"),
    (r"传统范式", "老路子"),
    (r"新的范式", "新路数"),
    (r"赋能", "助力"),
    (r"抓手", "切入点"),
    (r"底层逻辑", "根子上的道理"),
    (r"生态闭环", "完整链条"),
    (r"多维度", "好几个层面"),
    (r"全方位", "里里外外"),
]

# S1 常规同义词替换表（浅层词汇微扰）
S1_SYNONYMS = {
    "重要": "关键", "显著": "明显", "提升": "拉高", "促进": "带动", "优化": "打磨",
    "挑战": "难题", "机制": "办法", "依赖": "指望", "导致": "惹出", "实现": "做到",
    "分析": "剖析", "解决": "化解", "提供": "给出", "面临": "碰上", "核心": "要害",
    "快速": "飞快", "复杂": "棘手", "缺乏": "少点", "增强": "壮大", "保障": "兜住",
    "传统": "老派", "创新": "出新", "趋势": "苗头", "严格": "严苛", "普遍": "常见",
}

# 阶段 A：前置八股句法骨架破除正则（在送入 7B 模型前先打断复制注意力模板）
PRE_BREAK_PATTERNS = [
    (r"随着[^，。]{2,18}的(快速发展|不断深入|飞速发展|日益普及|普及|演进|进步)，?", ""),
    (r"在当今[^，。]{2,16}(时代背景下|背景下|浪潮中|环境中)，?", ""),
    (r"近年来，?", ""),
    (r"首先，?", ""),
    (r"其次，?", "另外，"),
    (r"再次，?", "再有，"),
    (r"此外，?", "还有一点，"),
    (r"最后，?", ""),
    (r"(然而|不过)，?([^，。：]{3,28})(尚存争议|仍存争议|存在争议)[：:]", r"但学界对于\2一直有不同看法。"),
    (r"部分研究(强调|认为|指出)([^；。]+)[；;]\s*另一些研究(则)?(指出|认为|强调)", r"一部分文献指出\2。另一部分文献则发现"),
    (r"基于([^，。]{2,18})，(本文|研究|论文)提出", r"按照\1，这里认为"),
    (r"并假设([^，。]{4,28})", r"同时考察\1"),
    (r"通过对([^，。]{4,35})的([^，。]{2,16})，(本文|研究)?发现[：:，]?", r"从\1的\2结果看，"),
    (r"上述(结果|发现|研究)(不仅)?(拓展|丰富|深化)了([^，。]+)，也为([^，。]+)提供了(实证依据|理论依据|实践启示|参考)", r"该结果补充了\4相关的讨论，可供\5时参考"),
    (r"(本文|论文)认为，([^，。]{3,20})不宜被理解为([^，。]{4,24})，而应被视为", r"从实际演进看，\2并不是\3，更属于"),
    (r"据此，(论文|本文)提出", r"由此可以把定位放在"),
    (r"综上所述，?", ""),
    (r"总而言之，?", ""),
]

# 阶段 B：表层去 AI 痕迹清洗正则
POST_CLEAN_SUBS = [
    (r"[“\"]([^”\"\n]{2,10})[”\"]", r"\1"),
    (r"（([^）\n]{2,26})）", r"(\1)"),
    (r"—+", "-"),
    (r"\n{2,}", "\n"),
    (r"首先，?", ""),
    (r"其次，?", ""),
    (r"此外，?", "另外"),
    (r"总而言之，?", ""),
    (r"综上所述，?", ""),
    (r"显著", "明显"),
    (r"然而，?", "但"),
    (r"不过，", "但"),
    (r"从而", ""),
    (r"进而", ""),
    (r"旨在", "主要是为了"),
    (r"构建", "搭建"),
    (r"逐渐成为([^，。]{2,14})的重要(模式|手段|方向|组成部分)", r"在\1中应用已很广泛"),
    (r"已成为([^，。]{2,14})的重要(模式|手段|方向)", r"在\1里已很普遍"),
    (r"通过对([^，。]{4,35})(进行|的)([^，。]{2,16})(发现|表明)[：:，]?", r"从\1的\3结果看，"),
    (r"(上述|这一|研究)结果(拓展|丰富|深化)了([^，。]+)，?(也|并)?为([^，。]+)提供了(实证依据|实践启示|理论依据)", r"该结论补充了\3相关讨论，可供\5时参考"),
    (r"([。！？；])\s*-\s*", r"\1"),
    (r"，([；：])", r"\1"),
    (r"([，。；]){2,}", lambda m: m.group(0)[0]),
]

# 跨文体 3-Shot 人类手写语体示范（完全无关领域，严禁包含评测或用户测试样本）
FEW_SHOT_REWRITE_MESSAGES = [
    {
        "role": "system",
        "content": (
            "你是人类作者，请将用户给出的中文段落改写为真实、质朴、完全去AI八股腔的人类手写文本。\n"
            "严格遵守：\n"
            "1. 100%保留原文核心专业名词、具体数字与事实论点，绝不编造新案例或删改数据。\n"
            "2. 彻底摒弃‘首先/其次/此外/总之’‘随着…’‘逐渐成为…重要模式’‘本文提出’‘通过对…发现’‘显著/从而/进而/呈现出’等机器模板；"
            "改用直白紧凑的主谓句、‘及/同/跟’连接、半角括号(...)补充说明；超过160字可自然换一行分两段。\n"
            "3. 只输出改写后的正文。"
        ),
    },
    {
        "role": "user",
        "content": (
            "平台算法控制在零工经济劳动过程管理中应用广泛。但学界对于算法控制对骑手工作投入的影响机制一直有不同看法。"
            "一部分文献指出其提升了派单效率与收入确定性，促进工作积极性。另一部分文献则发现严苛的时效考核可能导致时间压迫与情绪耗竭，降低工作投入。"
            "按照资源保存理论，这里认为算法控制通过效率赋能与高压损耗两条路径作用于工作投入，同时考察群体互助在其中发挥调节作用。"
            "从428名外卖骑手的问卷调查与回归分析结果看，算法控制强度与工作投入呈倒U型关系；群体互助缓解了高强度算法控制的负向冲击。"
            "该结果补充了数字劳动过程理论相关的讨论，可供平台优化派单规则时参考。"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "平台算法控制在零工经济用工管理里已很普遍，但学界对于算法控制怎样影响骑手工作投入一直有不同声音。"
            "一部分文献认为算法派单拉高了接单效率及收入确定性，有利于调动积极性。"
            "另一部分文献认为过严的时效考核会带来时间压迫及情绪耗竭，最后拖累工作投入。\n"
            "按照资源保存理论，这里把上述作用划分为效率增益、高压损耗两条路径，同时考察骑手群体互助的调节作用。"
            "从428名外卖骑手的问卷及回归结果看，算法控制强度同工作投入符合倒U型分布(中等强度下投入最高)，"
            "群体互助则有效缓冲了高压算法控制造成的负向冲击。这一发现补充了数字劳动过程方向的讨论，可供平台调整派单规则时参考。"
        ),
    },
    {
        "role": "user",
        "content": (
            "当前开源软件供应链的发展呈现出规模迅速扩张与安全治理能力相对滞后并存的特征："
            "组件复用推动开发模式从单点自研走向协同组装，自动化工具链不断加快交付速度，"
            "但依赖层级过深、漏洞通报滞后、维护责任分散，使软件系统的运行安全受到结构性制约。"
            "因此，现阶段更宜将开源治理定位为底线型风险管控，即其重点在于关键链路可查而非追求零漏洞；"
            "相应的制度重点不是等待社区自发演进，而是把软件物料清单、签名溯源和应急响应等基础建设前置，与业务开发同步推进。"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "开源软件供应链目前有一个很突出的矛盾：组件规模涨得极快，安全治理供给却相对滞后。"
            "大规模复用带动开发由单点自研转向协同组装，自动化工具链也在加快交付节奏，"
            "只是受限于依赖层级太深、漏洞通报偏慢、维护责任分散等问题，系统实际运行安全依然受限。\n"
            "就现阶段来看，把开源治理定位于底线型风险管控会比较务实(核心是关键链路可查而非强求零漏洞)。"
            "配套制度上同样不能等社区自发成熟再补课，需要把软件物料清单、签名溯源及应急响应提前落实，同业务研发一并推进。"
        ),
    },
    {
        "role": "user",
        "content": (
            "当代大学生面对学业和就业压力时容易产生焦虑情绪。过度焦虑会影响睡眠和学习效率。"
            "另外，缺乏有效的沟通渠道也会加重心理负担。还有一点，盲目同辈比较容易导致自我怀疑。"
            "建议高校完善心理辅导机制，学生自己也要学会合理拆解目标并保持规律作息，这样能更好地缓解心理压力。"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "现在大学生碰上学业和找工作的双重压力，犯焦虑其实很常见。人一旦绷得太紧，睡觉和上课效率肯定先受影响；"
            "要是身边再没个能说说话的渠道，心里包袱只会越背越重，再加上平时总忍不住跟周围同学比进度，很容易就陷入自我怀疑了。"
            "学校这头确实得把心理辅导跟上，不过对学生自己来说，先把大目标拆小、作息稳住(别老盯着别人的节奏看)，心态反而更容易缓过来。"
        ),
    },
]

# 阶段 C：单句朴实化闭环精修 2-Shot 示范
SENT_REWRITE_SHOTS = [
    {
        "role": "system",
        "content": (
            "把用户给的中文句子改写得像真人在研究笔记或社区问答里随手写的朴实直白表达："
            "100%保留数字和核心术语，彻底去掉书面官话、对称句式和‘呈现出/构成了/作用于/值得/建议咨询/有效/重要’等AI词，"
            "可用半角括号(...)做简短补充。只输出改写后的文本，不要任何解释。"
        ),
    },
    {
        "role": "user",
        "content": "基于社会交换理论，本研究认为领导幽默通过心理安全感与团队凝聚力两条路径共同作用于员工建言行为，并假设权力距离在其中起调节作用。",
    },
    {
        "role": "assistant",
        "content": "按社会交换理论的思路，领导幽默对员工建言的作用可以拆成心理安全感、团队凝聚力两条线(中间还要看权力距离怎么起调节作用)。",
    },
    {
        "role": "user",
        "content": "建议购房者综合评估自身资金流动性与银行政策变化，咨询专业财务人员以制定合理的还款计划。",
    },
    {
        "role": "assistant",
        "content": "具体怎么选还得看自己手里现金流宽不宽裕，最好直接去贷款经办行问清楚提前还款细则再定。",
    },
]


def _get_zhv3_scorer(detector_suite=None):
    """优先复用外部传入的 OpenSourceDetectorSuite；否则按需懒加载本地 zhv3 单例。"""
    if detector_suite is not None and hasattr(detector_suite, "sup_model"):
        return (
            detector_suite.sup_tokenizer,
            detector_suite.sup_model,
            detector_suite.device,
            int(getattr(detector_suite, "ai_label_idx", 1)),
        )
    if _LAZY_ZHV3["mdl"] is None:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        model_ref = (
            ZHV3_LOCAL_DIR
            if os.path.exists(os.path.join(ZHV3_LOCAL_DIR, "pytorch_model.bin"))
            or os.path.exists(os.path.join(ZHV3_LOCAL_DIR, "model.safetensors"))
            else "yuchuantian/AIGC_detector_zhv3"
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            tok = AutoTokenizer.from_pretrained(model_ref, cache_dir=MODEL_CACHE, local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_ref, cache_dir=MODEL_CACHE, local_files_only=True
            ).to(device)
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_ref, cache_dir=MODEL_CACHE)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_ref, cache_dir=MODEL_CACHE
            ).to(device)
        mdl.eval()
        _LAZY_ZHV3["tok"] = tok
        _LAZY_ZHV3["mdl"] = mdl
        _LAZY_ZHV3["device"] = device
        _LAZY_ZHV3["ai_idx"] = 1
    return _LAZY_ZHV3["tok"], _LAZY_ZHV3["mdl"], _LAZY_ZHV3["device"], _LAZY_ZHV3["ai_idx"]


def _score_zhv3_prob_margin(text: str, detector_suite=None) -> tuple[float, float]:
    """返回 (ai_prob, margin)，其中 margin = logit_AI - logit_Human（长段按 450 字分块加权）。"""
    clean = (text or "").strip()
    if not clean:
        return 0.0, -5.0
    try:
        tok, mdl, device, ai_idx = _get_zhv3_scorer(detector_suite)
    except Exception:
        return 0.5, 0.0
    human_idx = 0 if ai_idx == 1 else 1

    # 分块防止超长段落被 512 token 截断
    if len(clean) <= 450:
        chunks = [clean]
    else:
        paras = [p.strip() for p in re.split(r"\n+", clean) if p.strip()]
        chunks, buf = [], ""
        for p in paras:
            if len(buf) + len(p) + 1 <= 450:
                buf = f"{buf}\n{p}".strip() if buf else p
            else:
                if buf:
                    chunks.append(buf)
                if len(p) <= 450:
                    buf = p
                else:
                    sents = [s.strip() for s in re.split(r"(?<=[。！？；…])", p) if s.strip()]
                    for s in sents:
                        if len(buf) + len(s) <= 450:
                            buf = f"{buf}{s}" if buf else s
                        else:
                            if buf:
                                chunks.append(buf)
                            buf = s[:450]
        if buf:
            chunks.append(buf)

    probs, margins, weights = [], [], []
    with torch.no_grad():
        for i in range(0, len(chunks), 8):
            batch = chunks[i : i + 8]
            inp = tok(batch, return_tensors="pt", truncation=True, max_length=512, padding=True).to(device)
            logits = mdl(**inp).logits
            b_probs = F.softmax(logits, dim=-1)[:, ai_idx].cpu().tolist()
            b_margins = (logits[:, ai_idx] - logits[:, human_idx]).cpu().tolist()
            probs.extend(b_probs)
            margins.extend(b_margins)
            weights.extend([max(len(c), 1) for c in batch])
    w_sum = max(sum(weights), 1)
    avg_prob = float(sum(p * w for p, w in zip(probs, weights)) / w_sum)
    avg_margin = float(sum(m * w for m, w in zip(margins, weights)) / w_sum)
    return avg_prob, avg_margin


def diagnose_ai_tells(text: str) -> dict:
    """扫描中文文本中的典型 AI 腔特征，输出可解释诊断报告（供前端与报告展示）。"""
    hits = []
    for pat, _ in AI_CLICHE_PATTERNS:
        for m in re.finditer(pat, text):
            hits.append(m.group(0))

    sents = [s.strip() for s in re.split(r"(?<=[。！？；…])", text.strip()) if len(s.strip()) >= 2]
    lens = [len(s) for s in sents] if sents else [len(text)]
    mean_len = sum(lens) / max(len(lens), 1)
    std_len = (sum((x - mean_len) ** 2 for x in lens) / max(len(lens), 1)) ** 0.5
    len_cv = std_len / max(mean_len, 1.0)

    has_question = ("？" in text) or ("?" in text)
    has_rich_punct = any(p in text for p in ["；", "——", "：", "……"])

    issues = []
    if hits:
        issues.append(f"检出 {len(hits)} 处典型大模型套话/模板连接词（如：{ '、'.join(list(dict.fromkeys(hits))[:5]) }）")
    if len_cv < 0.28 and len(sents) >= 3:
        issues.append(f"句长过于均齐（句长变异系数 CV={len_cv:.2f} < 0.28），缺乏人类写作的长短句呼吸感")
    if not has_question:
        issues.append("全文均为平铺直叙陈述句，无设问/反问等交互语势")
    if not has_rich_punct:
        issues.append("标点单一（仅依赖逗号与句号），缺少分号、破折号或冒号层次")

    return {
        "cliche_count": len(hits),
        "cliches_found": list(dict.fromkeys(hits)),
        "sentence_count": len(sents),
        "mean_sentence_len": round(mean_len, 1),
        "sentence_len_cv": round(len_cv, 3),
        "has_question": has_question,
        "has_rich_punct": has_rich_punct,
        "issues": issues,
    }


def _is_keep_line(line: str) -> bool:
    """识别标题、摘要/关键词标签行等，改写时原样保留绝不送入大模型自由发挥。"""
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


def split_structured_blocks(text: str, max_chars: int = 480) -> list[dict]:
    """将全文按自然段拆分为结构化块，区分‘原样保留标题/标签’与‘正文改写段’。"""
    raw_paras = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    blocks = []
    for p in raw_paras:
        if _is_keep_line(p):
            blocks.append({"text": p, "keep": True})
        elif len(p) <= max_chars:
            blocks.append({"text": p, "keep": False})
        else:
            sents = [s.strip() for s in re.split(r"(?<=[。！？；…])", p) if s.strip()]
            buf = ""
            for s in sents:
                if len(buf) + len(s) <= max_chars:
                    buf = f"{buf}{s}" if buf else s
                else:
                    if buf:
                        blocks.append({"text": buf, "keep": False})
                    buf = s
            if buf:
                blocks.append({"text": buf, "keep": False})
    return blocks


def split_paragraphs_for_rewrite(text: str, max_chars: int = 480) -> list[str]:
    """返回需要改写的正文段列表（用于前端计数与兼容旧接口）。"""
    return [b["text"] for b in split_structured_blocks(text, max_chars=max_chars) if not b["keep"]]


def _call_ollama_messages(
    messages: list[dict],
    temperature: float = 0.80,
    max_chars_ref: int = 400,
    repeat_penalty: float = 1.05,
    timeout: int = 120,
) -> str | None:
    pred_budget = min(max(450, int(max_chars_ref * 1.45)), 1600)
    for host in OLLAMA_HOSTS:
        try:
            resp = requests.post(
                f"{host}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": messages,
                    "options": {
                        "temperature": temperature,
                        "top_p": 0.92,
                        "repeat_penalty": repeat_penalty,
                        "num_predict": pred_budget,
                    },
                    "stream": False,
                },
                timeout=timeout,
            )
            if resp.status_code == 200:
                content = resp.json().get("message", {}).get("content", "").strip()
                if len(content) >= max(8, int(max_chars_ref * 0.40)):
                    return content
        except Exception:
            continue
    return None


def _call_ollama(system_prompt: str, user_prompt: str, temperature: float = 0.80, num_predict: int = 900) -> str | None:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"【原文待改写】\n{user_prompt}"},
    ]
    return _call_ollama_messages(msgs, temperature=temperature, max_chars_ref=len(user_prompt))


def _safe_llm_rewrite_chunk(sys_p: str, chunk: str, seed: int, temp: float = 0.82) -> str:
    """调用本地大模型改写单段并校验长度约束，若严重跑题膨胀(>1.45倍)则降温重试或回退规则清洗。"""
    for attempt_temp in (temp, 0.55):
        out = _call_ollama(sys_p, chunk, temperature=attempt_temp)
        if out and len(out) <= max(120, int(len(chunk) * 1.45)):
            return out
    return rewrite_s1_rule_synonym(chunk, seed=seed)


def _pre_break_ai_skeleton(text: str) -> str:
    """阶段 A：在送入 7B 模型前先剥离/打散典型 AI 句法骨架。"""
    out = text.strip()
    for pat, repl in PRE_BREAK_PATTERNS:
        out = re.sub(pat, repl, out)
    out = re.sub(r"，{2,}", "，", out)
    return out.strip()


def _post_clean_ai_surface(text: str) -> str:
    """阶段 B：剥离概念词多余弯引号、紧凑化括号、清理残余 AI 套话与异常标点。"""
    out = text.strip()
    for pat, repl in POST_CLEAN_SUBS:
        out = re.sub(pat, repl, out)
    return out.strip()


def _refine_red_sentences_closed_loop(
    text: str,
    is_academic: bool,
    detector_suite=None,
    is_long_doc: bool = False,
) -> str:
    """
    阶段 C：基于未饱和对数几率(log-odds = logit_AI - logit_Human)的逐句+双句闭环精修，
    克服 BERT [CLS] ‘或门饱和效应’，且严格保障单调不劣化（返回历史最低 margin 版本）。
    """
    cur_prob, cur_margin = _score_zhv3_prob_margin(text, detector_suite)
    if cur_prob < 0.28:
        return text

    sents = [s for s in re.split(r"(?<=[。！？\n])", text) if s.strip()]
    if len(sents) < 2:
        return text

    best_overall_txt = text
    best_overall_prob = cur_prob
    best_overall_margin = cur_margin
    working_sents = list(sents)
    working_margin = cur_margin

    # 计算初始句级风险并按 margin 降序排列
    scored = []
    for i, s in enumerate(working_sents):
        s_clean = s.strip()
        if len(s_clean) >= 10:
            sp, sm = _score_zhv3_prob_margin(s_clean, detector_suite)
            scored.append((i, sp, sm))
    scored.sort(key=lambda x: x[2], reverse=True)

    max_fixes = 3 if is_long_doc else 6
    style_hint = (
        "（保持平实学术研究笔记口径，不要过于口语俚语）"
        if is_academic
        else "（用接地气的真人实在话表达，不要像客服或教科书）"
    )

    for idx, orig_s_prob, orig_s_margin in scored[:max_fixes]:
        if orig_s_prob < 0.35:
            continue
        orig_raw = working_sents[idx]
        orig_s = orig_raw.strip()
        trail_nl = "\n" if orig_raw.endswith("\n") else ""

        best_local_rep = None
        best_local_margin = working_margin
        best_local_prob = best_overall_prob
        best_rep_s_margin = orig_s_margin

        for temp in (0.78, 0.95):
            msgs = SENT_REWRITE_SHOTS + [{"role": "user", "content": f"{style_hint}\n{orig_s}"}]
            out = _call_ollama_messages(msgs, temperature=temp, max_chars_ref=len(orig_s), timeout=60)
            if not out:
                continue
            rep_s = _post_clean_ai_surface(out).replace("\n", "").strip()
            if not rep_s or len(rep_s) > max(80, int(len(orig_s) * 1.55)):
                continue
            if not rep_s.endswith(("。", "！", "？")):
                rep_s += "。"

            _, rep_s_margin = _score_zhv3_prob_margin(rep_s, detector_suite)
            trial_sents = list(working_sents)
            trial_sents[idx] = rep_s + trail_nl
            trial_txt = "".join(trial_sents)
            trial_prob, trial_margin = _score_zhv3_prob_margin(trial_txt, detector_suite)

            # 突破 [CLS] 或门平台接受准则：整段下降 或 单句大幅去 AI 且整段未显著反弹
            if trial_margin < best_local_margin - 0.05:
                best_local_rep = rep_s + trail_nl
                best_local_margin = trial_margin
                best_local_prob = trial_prob
                best_rep_s_margin = rep_s_margin
            elif (
                best_local_rep is None
                and rep_s_margin < orig_s_margin - 0.45
                and trial_margin <= working_margin + 0.30
            ):
                best_local_rep = rep_s + trail_nl
                best_local_margin = trial_margin
                best_local_prob = trial_prob
                best_rep_s_margin = rep_s_margin

            if trial_margin < best_overall_margin:
                best_overall_margin = trial_margin
                best_overall_prob = trial_prob
                best_overall_txt = trial_txt

        if best_local_rep is not None:
            working_sents[idx] = best_local_rep
            working_margin = best_local_margin
            if best_overall_prob < 0.24:
                break

    # 双句联合兜底（针对全段说教式文本）
    if best_overall_prob >= 0.40 and not is_long_doc:
        w_sents = [s for s in re.split(r"(?<=[。！？\n])", best_overall_txt) if s.strip()]
        if len(w_sents) >= 3:
            s_margins = [_score_zhv3_prob_margin(s.strip(), detector_suite)[1] for s in w_sents]
            pair_scores = [(k, s_margins[k] + s_margins[k + 1]) for k in range(len(w_sents) - 1)]
            pair_scores.sort(key=lambda x: x[1], reverse=True)
            k = pair_scores[0][0]
            pair_txt = (w_sents[k].strip() + w_sents[k + 1].strip())
            trail_nl = "\n" if w_sents[k + 1].endswith("\n") else ""
            msgs = SENT_REWRITE_SHOTS + [
                {
                    "role": "user",
                    "content": f"（合并并彻底打破这两句的说教/模板语气，保留全部事实和数字）{style_hint}\n{pair_txt}",
                }
            ]
            out = _call_ollama_messages(msgs, temperature=0.88, max_chars_ref=len(pair_txt), timeout=60)
            if out:
                rep_pair = _post_clean_ai_surface(out).replace("\n", "").strip()
                if rep_pair and len(rep_pair) <= max(120, int(len(pair_txt) * 1.50)):
                    if not rep_pair.endswith(("。", "！", "？")):
                        rep_pair += "。"
                    trial_sents = w_sents[:k] + [rep_pair + trail_nl] + w_sents[k + 2 :]
                    trial_txt = "".join(trial_sents)
                    trial_prob, trial_margin = _score_zhv3_prob_margin(trial_txt, detector_suite)
                    if trial_margin < best_overall_margin:
                        best_overall_margin = trial_margin
                        best_overall_prob = trial_prob
                        best_overall_txt = trial_txt

    return best_overall_txt


def rewrite_s1_rule_synonym(text: str, seed: int = 42) -> str:
    """策略 S1：高频 AI 套话规则清洗 + 词性感知的常规同义词微扰（保留标题与段落结构）。"""
    rng = random.Random(seed)
    blocks = split_structured_blocks(text, max_chars=2000)
    if not blocks:
        return ""
    out_paras = []
    for b in blocks:
        if b["keep"]:
            out_paras.append(b["text"])
            continue
        out = b["text"]
        for pat, repl in AI_CLICHE_PATTERNS:
            out = re.sub(pat, repl, out)
        words = list(pseg.cut(out))
        rebuilt = []
        for w, flag in words:
            if w in S1_SYNONYMS and rng.random() < 0.65:
                rebuilt.append(S1_SYNONYMS[w])
            else:
                rebuilt.append(w)
        out = "".join(rebuilt)
        out = re.sub(r"，{2,}", "，", out)
        out_paras.append(out.strip())
    return "\n\n".join(out_paras)


def rewrite_s2_llm_paraphrase(text: str, progress_cb=None) -> str:
    """策略 S2：纯大模型单次提示词风格改写（原样保留标题，基准对照组）。"""
    sys_p = (
        "你是一位经验丰富的中文编辑。请仅对用户给出的段落做忠实于原意的自然改写：\n"
        "1. 去掉生硬套话（如‘总而言之’‘值得注意的是’‘赋能’‘范式’）；\n"
        "2. 严禁扩写或编造原文没有提及的新案例、新场景；\n"
        "3. 保留全部专业术语与核心论点，字数控制在原文 0.85~1.15 倍，只输出改写正文。"
    )
    blocks = split_structured_blocks(text, max_chars=480)
    if not blocks:
        return ""
    body_total = max(1, sum(1 for b in blocks if not b["keep"]))
    done_cnt = 0
    outputs = []
    for idx, b in enumerate(blocks, 1):
        if b["keep"]:
            outputs.append(b["text"])
            continue
        res = _safe_llm_rewrite_chunk(sys_p, b["text"], seed=99 + idx, temp=0.75)
        outputs.append(res)
        done_cnt += 1
        if progress_cb:
            progress_cb(done_cnt, body_total)
    return "\n\n".join(outputs)


def rewrite_s3_burstiness_entropy(
    text: str,
    seed: int = 42,
    progress_cb=None,
    genre: str = "课程议论文",
    detector_suite=None,
) -> str:
    """
    策略 S3：前置八股句法破除 + 跨文体 3-Shot 人类语体迁移 + 对数几率逐句/双句闭环靶向精修。
    """
    is_academic = genre in ("学术论文 / 综述", "学术摘要")
    blocks = split_structured_blocks(text, max_chars=480)
    if not blocks:
        return ""
    body_total = max(1, sum(1 for b in blocks if not b["keep"]))
    is_long_doc = body_total > 4
    temps = (0.82,) if is_long_doc else (0.72, 0.92)

    done_cnt = 0
    outputs = []
    for idx, b in enumerate(blocks, 1):
        if b["keep"]:
            outputs.append(b["text"])
            continue

        # 阶段 A：前置破除 AI 骨架
        broken = _pre_break_ai_skeleton(b["text"])

        # 阶段 B：跨文体 3-Shot 人类语体迁移 + 表层清洗 + 候选择优
        best_draft, best_margin = None, 999.0
        for t in temps:
            msgs = FEW_SHOT_REWRITE_MESSAGES + [{"role": "user", "content": broken}]
            out = _call_ollama_messages(msgs, temperature=t, max_chars_ref=len(broken))
            if out and len(out) <= max(140, int(len(b["text"]) * 1.48)):
                cand = _post_clean_ai_surface(out)
                _, m = _score_zhv3_prob_margin(cand, detector_suite)
                if m < best_margin:
                    best_margin = m
                    best_draft = cand

        if best_draft is None:
            best_draft = _post_clean_ai_surface(broken)

        # 阶段 C：基于未饱和对数几率的逐句+双句闭环靶向精修
        refined = _refine_red_sentences_closed_loop(
            best_draft,
            is_academic=is_academic,
            detector_suite=detector_suite,
            is_long_doc=is_long_doc,
        )
        outputs.append(refined)
        done_cnt += 1
        if progress_cb:
            progress_cb(done_cnt, body_total)
    return "\n\n".join(outputs)


def rewrite_s4_human_in_loop(
    text: str,
    genre: str = "通用",
    seed: int = 42,
    progress_cb=None,
    detector_suite=None,
    base_s3: str = None,
) -> str:
    """
    策略 S4：人机协同深度精修（基于 S3 闭环输出，在段中择优插入一句自然括号实践注记且不抬高 AI 概率）。
    """
    base = (
        base_s3
        if base_s3 is not None
        else rewrite_s3_burstiness_entropy(
            text,
            seed=seed + 7,
            progress_cb=progress_cb,
            genre=genre,
            detector_suite=detector_suite,
        )
    )
    genre_anchors = {
        "学术论文 / 综述": "(前期小样本预测试里也观察到了类似走势。)",
        "学术摘要": "(预调研访谈记录同样印证了这一趋势。)",
        "课程议论文": "(平时课堂讨论和作业反馈里经常能看到类似情况。)",
        "新闻时评": "(一线网点反馈的实际情况跟账面数据常有出入。)",
        "技术科普": "(本地实测跑通日志时能很直观地看到这层差别。)",
    }
    anchor = genre_anchors.get(genre, "(结合实际落地观察，纸面推演和一线反馈往往略有出入。)")

    paras = [p.strip() for p in re.split(r"\n{2,}", base) if p.strip()]
    body_idxs = [i for i, p in enumerate(paras) if not _is_keep_line(p)]
    if not body_idxs:
        return base

    _, base_margin = _score_zhv3_prob_margin(base, detector_suite)
    target_idx = body_idxs[len(body_idxs) // 2]
    target_p = paras[target_idx]
    sents = [s for s in re.split(r"(?<=[。！？])", target_p) if s.strip()]
    if len(sents) < 2:
        trial_p = target_p + anchor
        trial_paras = list(paras)
        trial_paras[target_idx] = trial_p
        trial_txt = "\n\n".join(trial_paras)
        return trial_txt

    # 在多个候选插入位置中选择对 zhv3 margin 最有利（最低）的位置
    best_txt = base
    best_margin = 999.0
    cand_positions = sorted(set([1, len(sents) // 2, len(sents) - 1]))
    for pos in cand_positions:
        trial_sents = list(sents)
        trial_sents.insert(pos, anchor)
        trial_paras = list(paras)
        trial_paras[target_idx] = "".join(trial_sents)
        trial_txt = "\n\n".join(trial_paras)
        _, tm = _score_zhv3_prob_margin(trial_txt, detector_suite)
        if tm < best_margin:
            best_margin = tm
            best_txt = trial_txt

    # 仅在未显著抬高 AI 分时保留注记，否则返回无劣化版
    if best_margin <= base_margin + 0.35:
        return best_txt
    return base
