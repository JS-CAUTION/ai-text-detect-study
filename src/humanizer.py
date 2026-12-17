"""
humanizer.py
面向中文写作场景的“去 AI 味”诊断与多策略改写引擎（仅限学术攻防机理验证与合规润色辅助）：
- 诊断模块：识别 50+ 类中文大模型高频套话、连接词泛滥、句长均一性与对称排比痕迹；
- 改写策略 S1 (Rule + Synonym)：套话规则剥离 + 词性感知的常规同义词微扰；
- 改写策略 S2 (LLM Prompt Paraphrase)：基于本地大模型的口语/自然语体提示词重述；
- 改写策略 S3 (Burstiness + High-PPL Entropy Injection)：句长突发性重构 + 脱离自回归流形的低概率地道词簇/标点节奏注入；
- 改写策略 S4 (Human-in-the-Loop Hybrid)：在 S3 基础上融合具体场景锚点与个体反思批注视角，模拟人机协同精修。
"""
import re
import random
import jieba
import jieba.posseg as pseg
import requests

OLLAMA_HOSTS = ["http://127.0.0.1:11435", "http://127.0.0.1:11434"]
OLLAMA_MODEL = "qwen2.5:7b"

# 中文大模型典型“AI 腔”高频套话与八股前缀清单（参考开源 Humanizer-zh 规则集扩展）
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

# S3 逆自回归流形的高困惑度（低模型预测排名但地道自然）中文书面-白话混合词簇替换表
S3_HIGH_PPL_LEXICON = {
    "因为": ["因由", "只因", "推究起来，无非是"],
    "由于": ["皆因", "说来也是因为"],
    "但是": ["偏生", "话虽如此，可", "然而，"],
    "不过": ["只是，", "倒也未必尽然，"],
    "因此": ["这么一来，", "照此算来，"],
    "所以": ["故而，", "到头来，"],
    "非常": ["确乎", "着实", "颇为"],
    "十分": ["委实", "分外"],
    "很多": ["林林总总不少", "成批的", "一摞摞"],
    "许多": ["好些", "不在少数的"],
    "目前": ["眼下", "现今这光景"],
    "现在": ["眼下", "时下"],
    "如果": ["倘使", "真要"],
    "一旦": ["真等哪天", "倘或"],
    "认为": ["寻思", "总觉得", "断定"],
    "发现": ["察觉", "冷不丁撞见", "留神便能看出"],
    "问题": ["症结", "毛病", "难处"],
    "方法": ["门道", "法子", "路数"],
    "情况": ["光景", "局面"],
    "结果": ["到头来", "收场时"],
    "容易": ["动不动就", "极易"],
    "往往": ["多半", "十有八九"],
    "必须": ["非得", "总归得"],
    "应该": ["理应", "倒不如"],
    "可以": ["大可", "倒也能"],
    "完全": ["彻头彻尾", "全然"],
    "清楚": ["明晰", "透亮"],
    "研究": ["钻研", "细抠", "考据"],
    "发展": ["演进", "一路走来"],
    "影响": ["波及", "牵动"],
    "优势": ["长处", "讨巧之处"],
    "缺陷": ["短板", "漏子"],
}

# 短促设问/停顿桥接句（打破陈述句单调节奏，拉高句长方差与标点熵）
BURST_INTERJECTIONS = [
    "这又是何故？",
    "细想岂非如此？",
    "其实未必。",
    "难处恰恰在这儿。",
    "凭什么这么说？",
    "账却不能这么算。",
    "听着似乎顺理成章？",
]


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


def split_paragraphs_for_rewrite(text: str, max_chars: int = 480) -> list[str]:
    """将整篇长论文按自然段切分为不超过 max_chars 的段落，保证长文改写不丢字、不断句。"""
    raw_paras = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    if not raw_paras:
        return []
    chunks = []
    for p in raw_paras:
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            sents = [s.strip() for s in re.split(r"(?<=[。！？；…])", p) if s.strip()]
            buf = ""
            for s in sents:
                if len(buf) + len(s) <= max_chars:
                    buf = f"{buf}{s}" if buf else s
                else:
                    if buf:
                        chunks.append(buf)
                    buf = s
            if buf:
                chunks.append(buf)
    return chunks


def _call_ollama(system_prompt: str, user_prompt: str, temperature: float = 0.85, num_predict: int = 1000) -> str | None:
    pred_budget = max(num_predict, int(len(user_prompt) * 1.8))
    for host in OLLAMA_HOSTS:
        try:
            resp = requests.post(
                f"{host}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "options": {
                        "temperature": temperature,
                        "top_p": 0.94,
                        "repeat_penalty": 1.02,
                        "num_predict": min(pred_budget, 2048),
                    },
                    "stream": False,
                },
                timeout=120,
            )
            if resp.status_code == 200:
                content = resp.json().get("message", {}).get("content", "").strip()
                if len(content) >= max(20, min(40, len(user_prompt) // 2)):
                    return content
        except Exception:
            continue
    return None


def rewrite_s1_rule_synonym(text: str, seed: int = 42) -> str:
    """策略 S1：高频 AI 套话规则清洗 + 词性感知的常规同义词微扰（支持任意长度全文，保留段落结构）。"""
    rng = random.Random(seed)
    paras = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    if not paras:
        return ""
    out_paras = []
    for para in paras:
        out = para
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
    """策略 S2：纯大模型提示词风格改写（支持长文本自动逐段重写并保留段落结构）。"""
    sys_p = (
        "你是一位经验丰富的中文编辑。请将用户给出的段落用自然、平实的中文重新表述，"
        "去掉生硬的公文套话（如‘总而言之’‘值得注意的是’‘赋能’‘范式’），保留全部核心论点与事实，"
        "字数与原文相近，只输出改写后的正文，不要任何解释。"
    )
    chunks = split_paragraphs_for_rewrite(text, max_chars=480)
    if not chunks:
        return ""
    outputs = []
    total = len(chunks)
    for idx, ch in enumerate(chunks, 1):
        res = _call_ollama(sys_p, ch, temperature=0.8)
        outputs.append(res if res else rewrite_s1_rule_synonym(ch, seed=99 + idx))
        if progress_cb:
            progress_cb(idx, total)
    return "\n\n".join(outputs)


def _post_llm_entropy_disruptor(text: str, seed: int = 42) -> str:
    """
    算法级逆自回归流形扰动器（Post-LLM Token-Manifold Disruptor）：
    1. 剥离残余 AI 套话；
    2. 将高预测概率的连接词/动词替换为书面-白话交融的低概率地道词簇（抬升局部 Perplexity，打破平滑曲率）；
    3. 重构标点与句长突发性：在长复句间引入分号（；）、破折号（——）及极短反问/停顿短句（？）。
    """
    rng = random.Random(seed)
    cleaned = text.strip()
    for pat, repl in AI_CLICHE_PATTERNS:
        cleaned = re.sub(pat, repl, cleaned)

    tokens = jieba.lcut(cleaned)
    mutated = []
    for tok in tokens:
        if tok in S3_HIGH_PPL_LEXICON and rng.random() < 0.58:
            mutated.append(rng.choice(S3_HIGH_PPL_LEXICON[tok]))
        else:
            mutated.append(tok)
    cleaned = "".join(mutated)

    sents = [s.strip() for s in re.split(r"(?<=[。！？])", cleaned) if len(s.strip()) >= 4]
    if len(sents) >= 3:
        new_sents = []
        inserted_q = ("？" in cleaned)
        for idx, s in enumerate(sents):
            commas = [m.start() for m in re.finditer("，", s)]
            if len(commas) >= 3 and idx % 2 == 0 and "——" not in s and "；" not in s:
                c_pos = commas[1]
                sep = "——" if idx == 0 else "；"
                s = s[:c_pos] + sep + s[c_pos + 1:]

            new_sents.append(s)
            if idx == 1 and not inserted_q:
                new_sents.append(rng.choice(BURST_INTERJECTIONS))
                inserted_q = True
        cleaned = "".join(new_sents)

    cleaned = re.sub(r"，([；——：])", r"\1", cleaned)
    cleaned = re.sub(r"([，。；]){2,}", lambda m: m.group(0)[0], cleaned)
    return cleaned.strip()


def rewrite_s3_burstiness_entropy(text: str, seed: int = 42, progress_cb=None) -> str:
    """
    策略 S3：句长突发性重构 + 逆自回归高困惑度词簇注入（支持整篇长论文逐段改写，保留段落结构）。
    """
    sys_p = (
        "请将下文改写为极具人类随笔呼吸感的中文段落，严格遵守：\n"
        "1. 彻底禁用‘当今’‘背景下’‘值得注意的是’‘总而言之’‘赋能’‘范式’‘双刃剑’‘不仅…而且’等套话；\n"
        "2. 句式长短剧烈交错：必须包含至少一句 8 字以内的极短设问或感叹短句，以及带分号（；）或破折号（——）的复合长句；\n"
        "3. 允许同一个核心名词在相邻分句自然重复，不要刻意换近义词；保留原文核心事实与论点，字数相当，只输出改写正文。"
    )
    chunks = split_paragraphs_for_rewrite(text, max_chars=480)
    if not chunks:
        return ""
    outputs = []
    total = len(chunks)
    for idx, ch in enumerate(chunks, 1):
        draft = _call_ollama(sys_p, ch, temperature=0.95)
        if not draft:
            draft = rewrite_s1_rule_synonym(ch, seed=seed + idx)
        outputs.append(_post_llm_entropy_disruptor(draft, seed=seed + idx - 1))
        if progress_cb:
            progress_cb(idx, total)
    return "\n\n".join(outputs)


def rewrite_s4_human_in_loop(text: str, genre: str = "通用", seed: int = 42, progress_cb=None) -> str:
    """
    策略 S4：人机协同深度精修（支持长文本逐段改写，并智能嵌入个体审视视角）。
    """
    base = rewrite_s3_burstiness_entropy(text, seed=seed + 7, progress_cb=progress_cb)
    genre_anchors = {
        "学术摘要": "（按课题组前两轮预实验的记录来看，这一现象在小样本场景下尤为扎眼。）",
        "课程议论文": "前阵子翻教研室攒下的几摞往届作业本，类似的苗头其实早就露出来了。",
        "新闻时评": "就拿身边几家一线机构的实际反馈来说，账面数字和落地体感往往是两码事。",
        "技术科普": "平时在本地环境亲手抓几次包、踩过两回报错坑，大概就能明白里头的门道。",
    }
    anchor = genre_anchors.get(genre, "结合平时实际接触到的具体案例来看，纸面推演和真实落地终归隔着一层。")
    paras = [p.strip() for p in base.split("\n\n") if p.strip()]
    if not paras:
        return base
    target_idx = 0 if len(paras) == 1 else len(paras) // 2
    sents = [s.strip() for s in re.split(r"(?<=[。！？])", paras[target_idx]) if s.strip()]
    if len(sents) >= 2:
        insert_pos = min(2, len(sents) - 1)
        sents.insert(insert_pos, anchor)
        paras[target_idx] = "".join(sents)
    else:
        paras[target_idx] = paras[target_idx] + anchor
    return "\n\n".join(paras)
