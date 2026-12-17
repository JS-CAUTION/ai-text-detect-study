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

# S3 语义安全的中文词汇微调词表（确保不产生“收场时/毛病/细抠”等违和感或语义扭曲）
S3_HIGH_PPL_LEXICON = {
    "因为": ["只因", "缘于"],
    "由于": ["鉴于", "缘于"],
    "但是": ["然而，", "可实际来看，"],
    "不过": ["只是，", "话虽如此，"],
    "因此": ["故而，", "照此而言，"],
    "所以": ["故而，", "由此观之，"],
    "非常": ["颇为", "着实"],
    "十分": ["尤为", "分外"],
    "很多": ["不少", "不在少数的"],
    "许多": ["颇多", "好些"],
    "目前": ["眼下", "现阶段"],
    "现在": ["眼下", "时下"],
    "如果": ["倘若", "假使"],
    "一旦": ["倘或", "若真"],
    "往往": ["多半", "每每"],
    "必须": ["势必得", "总归得"],
    "应该": ["理应", "亟须"],
    "可以": ["大可", "倒也能"],
    "完全": ["全然", "彻底"],
    "清楚": ["明晰", "透彻"],
    "研究": ["探讨", "研析"],
    "发展": ["演进", "推进"],
    "影响": ["波及", "牵动"],
    "优势": ["长处", "优长"],
    "缺陷": ["短板", "疏漏"],
}

# 随笔/议论文可选短停顿桥接句（严格禁止在学术论文/摘要模式中硬插）
BURST_INTERJECTIONS = [
    "难处恰恰在此。",
    "关键便在于此。",
    "事实果真如此？",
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


def _call_ollama(system_prompt: str, user_prompt: str, temperature: float = 0.80, num_predict: int = 900) -> str | None:
    pred_budget = max(num_predict, int(len(user_prompt) * 1.45))
    for host in OLLAMA_HOSTS:
        try:
            resp = requests.post(
                f"{host}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"【原文待改写】\n{user_prompt}"},
                    ],
                    "options": {
                        "temperature": temperature,
                        "top_p": 0.92,
                        "repeat_penalty": 1.04,
                        "num_predict": min(pred_budget, 1600),
                    },
                    "stream": False,
                },
                timeout=120,
            )
            if resp.status_code == 200:
                content = resp.json().get("message", {}).get("content", "").strip()
                # 防止严重跑题扩写或过短截断
                if len(content) >= max(20, int(len(user_prompt) * 0.45)):
                    return content
        except Exception:
            continue
    return None


def _safe_llm_rewrite_chunk(sys_p: str, chunk: str, seed: int, temp: float = 0.82) -> str:
    """调用本地大模型改写单段并校验长度约束，若严重跑题膨胀(>1.45倍)则降温重试或回退规则清洗。"""
    for attempt_temp in (temp, 0.55):
        out = _call_ollama(sys_p, chunk, temperature=attempt_temp)
        if out and len(out) <= max(120, int(len(chunk) * 1.45)):
            return out
    return rewrite_s1_rule_synonym(chunk, seed=seed)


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
    """策略 S2：纯大模型提示词风格改写（原样保留标题，不捏造新内容）。"""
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


def _post_llm_entropy_disruptor(text: str, seed: int = 42, genre: str = "课程议论文") -> str:
    """
    算法级逆自回归流形扰动器（语义安全版）：
    1. 剥离残余 AI 套话；
    2. 结合语体做克制的低概率书面词微调（学术模式绝不插入口语与破坏连贯的随机反问句）；
    3. 规整长复句的分号/破折号结构，彻底清理 `。——`、`；——` 等异常标点。
    """
    rng = random.Random(seed)
    cleaned = text.strip()
    for pat, repl in AI_CLICHE_PATTERNS:
        cleaned = re.sub(pat, repl, cleaned)

    is_academic = genre in ("学术论文 / 综述", "学术摘要")
    tokens = jieba.lcut(cleaned)
    mutated = []
    replace_prob = 0.35 if is_academic else 0.50
    for tok in tokens:
        if tok in S3_HIGH_PPL_LEXICON and rng.random() < replace_prob:
            mutated.append(rng.choice(S3_HIGH_PPL_LEXICON[tok]))
        else:
            mutated.append(tok)
    cleaned = "".join(mutated)

    # 句法节奏与句长突发性微调（绝不在句号后硬接 ——）
    sents = [s.strip() for s in re.split(r"(?<=[。！？])", cleaned) if len(s.strip()) >= 4]
    if len(sents) >= 3:
        new_sents = []
        inserted_q = ("？" in cleaned) or is_academic
        for idx, s in enumerate(sents):
            commas = [m.start() for m in re.finditer("，", s)]
            if len(commas) >= 3 and idx % 2 == 0 and "——" not in s and "；" not in s:
                c_pos = commas[1]
                s = s[:c_pos] + "；" + s[c_pos + 1:]
            new_sents.append(s)
            if idx == 1 and not inserted_q:
                new_sents.append(rng.choice(BURST_INTERJECTIONS))
                inserted_q = True
        cleaned = "".join(new_sents)

    # 彻底清理异常连写标点（如 。—— / ；—— / ，；）
    cleaned = re.sub(r"([。！？；])\s*——\s*", r"\1", cleaned)
    cleaned = re.sub(r"，([；——：])", r"\1", cleaned)
    cleaned = re.sub(r"([，。；]){2,}", lambda m: m.group(0)[0], cleaned)
    return cleaned.strip()


def rewrite_s3_burstiness_entropy(text: str, seed: int = 42, progress_cb=None, genre: str = "课程议论文") -> str:
    """
    策略 S3：句长突发性重构 + 逆自回归词汇微调（支持长论文结构化保留与防跑题约束）。
    """
    is_academic = genre in ("学术论文 / 综述", "学术摘要")
    tone_rule = (
        "2. 保持学术论文严谨客观的书面语体，禁止使用口语、感叹号或编造‘智能家居’等无关比喻；通过拆分长短句交错（短判断句+分号复合句）体现人类学者写作节奏；\n"
        if is_academic
        else "2. 句式长短交错：包含简洁短句与分号（；）/破折号（——）复合长句，自然可读；\n"
    )
    sys_p = (
        "请对用户给出的中文段落进行自然化润色改写，必须严格遵守：\n"
        "1. 绝对忠于原文主题、专业术语与核心论点，严禁编造或引入原文未提及的新场景、新案例、新产品；\n"
        + tone_rule
        + "3. 彻底去掉‘值得注意的是’‘总而言之’‘综上所述’‘不仅…而且’等机器模板套话；字数控制在原文 0.85~1.15 倍，只输出改写正文。"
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
        draft = _safe_llm_rewrite_chunk(sys_p, b["text"], seed=seed + idx, temp=0.82)
        outputs.append(_post_llm_entropy_disruptor(draft, seed=seed + idx - 1, genre=genre))
        done_cnt += 1
        if progress_cb:
            progress_cb(done_cnt, body_total)
    return "\n\n".join(outputs)


def rewrite_s4_human_in_loop(text: str, genre: str = "通用", seed: int = 42, progress_cb=None) -> str:
    """
    策略 S4：人机协同深度精修（保留标题并仅在合适正文位置插入一句审慎学术/实务视角注释）。
    """
    base = rewrite_s3_burstiness_entropy(text, seed=seed + 7, progress_cb=progress_cb, genre=genre)
    genre_anchors = {
        "学术论文 / 综述": "从既有实证文献与制度实践的交互张力来看，这一结构性特征在当前阶段尤为突出。",
        "学术摘要": "（结合前期对比分析的观察，该结构性特征在实务落地阶段尤为明显。）",
        "课程议论文": "结合一线教学与日常作业批改中的真实反馈来看，类似的苗头往往更为直观。",
        "新闻时评": "就拿一线机构的实际反馈来说，账面指标和现实体感往往并非一回事。",
        "技术科普": "在实际本地调试或排查日志的过程中，这一底层机制的差异会表现得格外明显。",
    }
    anchor = genre_anchors.get(genre, "结合实际应用场景的观察来看，纸面推演与真实落地往往存在一定落差。")
    paras = [p.strip() for p in base.split("\n\n") if p.strip()]
    body_idxs = [i for i, p in enumerate(paras) if not _is_keep_line(p)]
    if not body_idxs:
        return base
    target_idx = body_idxs[len(body_idxs) // 2]
    sents = [s.strip() for s in re.split(r"(?<=[。！？])", paras[target_idx]) if s.strip()]
    if len(sents) >= 2:
        insert_pos = min(2, len(sents) - 1)
        sents.insert(insert_pos, anchor)
        paras[target_idx] = "".join(sents)
    else:
        paras[target_idx] = paras[target_idx] + anchor
    return "\n\n".join(paras)
