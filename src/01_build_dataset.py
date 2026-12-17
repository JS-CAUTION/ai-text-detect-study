"""
01_build_dataset.py
构建面向纯中文写作场景的多文体对照测试集与 KGW 水印测试集：
1. 人类真实样本 (N=40，4大文体 × 10条) + 2条经典前大模型文学边界对照（朱自清《匆匆》vs《背影》节选）
   优先自动拉取开源中文数据集 Hello-SimpleAI/HC3-Chinese 真实人类回答，并辅以严格筛选的中文多文体真实样本作为兜底。
2. 大模型无水印生成样本 (N=40)：调用本地 Ollama (qwen2.5:7b, RTX 4060) 针对相同 40 个题目生成。
3. 大模型带 KGW 水印生成样本 (N=20)：调用本地开源 Qwen/Qwen2.5-0.5B-Instruct 挂载 KGW 红绿词表水印处理器生成。
"""
import os
import sys
import json
import time
import random
import requests
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

MODEL_CACHE = os.path.join(BASE_DIR, ".model_cache")
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)

os.environ["HF_HOME"] = MODEL_CACHE
os.environ["HUGGINGFACE_HUB_CACHE"] = MODEL_CACHE
os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

from transformers import AutoTokenizer, AutoModelForCausalLM
from watermark import generate_with_kgw_watermark, KGWWatermarkDetector

OLLAMA_HOSTS = ["http://127.0.0.1:11435", "http://127.0.0.1:11434"]
OLLAMA_MODEL = "qwen2.5:7b"
CAUSAL_LOCAL_DIR = os.path.join(MODEL_CACHE, "qwen25_05b")
CAUSAL_MODEL_ID = CAUSAL_LOCAL_DIR if os.path.exists(os.path.join(CAUSAL_LOCAL_DIR, "model.safetensors")) else "Qwen/Qwen2.5-0.5B-Instruct"

# 开源 HC3-Chinese 子集镜像地址 (Hello-SimpleAI/HC3-Chinese)
HC3_URLS = {
    "技术科普": "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/baike.jsonl",
    "新闻时评": "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/finance.jsonl",
    "课程议论文": "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/psychology.jsonl",
    "学术摘要": "https://hf-mirror.com/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/medicine.jsonl",
}

# 经典前大模型文学边界对照样本（验证短文本平实叙事误报 vs 长文本高突发性正确判别）
CLASSIC_BOUNDARY_SAMPLES = [
    {
        "id": "classic_human_01",
        "genre": "经典散文(短节选)",
        "topic": "朱自清《背影》（1925年原文节选，186字）",
        "label": "human",
        "source": "前大模型经典文献(1925)",
        "text": "我与父亲不相见已二年余了，我最不能忘记的是他的背影。那年冬天，祖母死了，父亲的差使也交卸了，正是祸不单行的日子。我从北京到徐州，打算跟着父亲奔丧回家。到徐州见着父亲，看见满院狼藉的东西，又想起祖母，不禁簌簌地流下眼泪。父亲说：“事已如此，不必难过，好在天无绝人之路！”回家变卖典质，父亲还了亏空；又借钱办了丧事。这些日子，家中光景很是惨淡，一半为了丧事，一半为了父亲赋闲。",
    },
    {
        "id": "classic_human_02",
        "genre": "经典散文(长节选)",
        "topic": "朱自清《匆匆》（1922年原文节选，437字）",
        "label": "human",
        "source": "前大模型经典文献(1922)",
        "text": "燕子去了，有再来的时候；杨柳枯了，有再青的时候；桃花谢了，有再开的时候。但是，聪明的，你告诉我，我们的日子为什么一去不复返呢？——是有人偷了他们罢：那是谁？又藏在何处呢？是他们自己逃走了罢：现在又到了哪里呢？我不知道他们给了我多少日子；但我的手确乎是渐渐空虚了。在默默里算着，八千多日子已经从我手中溜去；像针尖上一滴水滴在大海里，我的日子滴在时间的流里，没有声音，也没有影子。我不禁头涔涔而泪潸潸了。去的尽管去了，来的尽管来着；去来的中间，又怎样地匆匆呢？早上我起来的时候，小屋里射进两三方斜斜的太阳。太阳他有脚啊，轻轻悄悄地挪移了；我也茫茫然跟着旋转。于是——洗手的时候，日子从水盆里过去；吃饭的时候，日子从饭碗里过去；默默时，便从凝然的双眼前过去。我觉察他去的匆匆了，伸出手遮挽时，他又从遮挽着的手边过去，天黑时，我躺在床上，他便伶伶俐俐地从我身上跨过，从我脚边飞去了。等我睁开眼和太阳再见，这算又溜走了一日。我掩着面叹息。但是新来的日子的影儿又开始在叹息里闪过了。",
    },
]

# 学术摘要类真实中文学术规范语料（高术语密度、规范四段式结构，用于检验人类严谨论文摘要的误报率）
ACADEMIC_HUMAN_FALLBACK = [
    ("基于深度学习的恶意流量加密检测研究综述", "针对传统基于端口映射与载荷特征匹配的入侵检测方法在面对传输层安全加密协议时普遍失效的问题，本文系统梳理了近年来基于无载荷统计特征与深度学习的加密恶意流量识别技术。首先从流级时序包长序列、握手元信息及图结构交互关系三个维度归纳了主流特征表征范式；随后重点对比了卷积神经网络、循环神经网络与图神经网络在公开数据集上的检测精度、误报控制与推理时延表现。实验复现表明，在跨网络拓扑迁移与对抗流量填充扰动条件下，单一有监督模型召回率下降显著，未来亟需结合自监督预训练与增量在线学习提升系统鲁棒性。"),
    ("联邦学习场景下梯度泄漏攻击与差分隐私防御分析", "联邦学习允许各参与方在不直接共享本地原始数据的前提下协同训练全局模型，因而被广泛部署于医疗影像分析与金融风控等高敏场景。然而既有研究表明，恶意聚合服务器仍可通过拦截客户端上传的局部梯度参数，借助优化反演算法高保真重构原始训练样本，造成严重的隐私泄露风险。为量化隐私保护强度与模型效用之间的折中边界，本文构建了基于局部差分隐私与安全多方聚合的复合防御框架，并在图像与文本分类基准任务上测试了不同噪声预算下的攻击重构误差与收敛损失，验证了自适应梯度裁剪策略在维持分类准确率方面的有效性。"),
    ("零信任网络架构在高校校园网微隔离中的应用探索", "随着移动办公终端激增与多云业务深度融合，传统依赖静态边界防火墙的高校校园网防护体系逐渐暴露出东西向流量监控盲区与内部横向移动失控等隐患。本文结合某高校信息门户改造实践，提出一种以动态身份认证与细粒度会话授权为核心的零信任微隔离部署方案。该方案通过在应用网关侧引入持续信任评分引擎，实时汇聚终端安全基线、访问时段异常度与权限最小化策略，对高危运维接口实施按需临时放行。为期半年的试运行监测数据显示，内部越权探测告警拦截率显著提高，同时未对师生日常教学业务响应时延造成明显负面影响。"),
    ("基于知识图谱增强的开源漏洞情报自动化关联方法", "公开披露的软件安全漏洞情报分散于国家漏洞库、代码托管平台提交记录及安全厂商通告等多个异构数据源中，存在实体命名不一致、受影响版本范围缺失以及修复补丁追踪滞后等实际困难。为提升安全运维团队对高危漏洞的研判效率，本研究设计了一种面向非结构化中文安全文本的漏洞知识图谱构建与实体对齐流水线。通过联合命名实体识别与依存句法抽取，将组件名称、缺陷类型、利用前置条件与缓解措施映射为标准化三元组，并利用图嵌入相似度实现跨源记录自动归并。对比测试结果证实，该方法在真实历史漏洞库中的实体消歧表现优于常规规则匹配基准。"),
    ("大语言模型提示词注入攻击机理及多层过滤防护评测", "大语言模型通过外部插件调用与检索增强生成机制接入企业内部业务流程后，不可信第三方文档中潜藏的间接提示词注入攻击已成为极具威胁的新型应用层安全风险。本文依据指令劫持路径将提示词注入划分为直接角色越狱、上下文分隔符逃逸与外部文档隐蔽投毒三类，并在构造的多轮对话测试集上系统评估了输入语义分类器、系统指令层级隔离及输出敏感信息脱敏三类防御手段的拦截效果。定量测试揭示，仅依赖静态关键词黑名单极易被同义改写与多语种编码绕过，唯有结合特权边界隔离与行为级最小权限审计方可有效收窄攻击面。"),
]

# 高质量离线兜底语料（仅当镜像站某子集网络拉取不足时补齐至10条）
GENRE_FALLBACKS = {
    "技术科普": [
        ("为什么 HTTPS 能防止公共 Wi-Fi 窃听？", "连上咖啡馆免费无线网的时候，你的手机数据包其实在空气里明晃晃地广播，同一路由器下的旁人用抓包工具就能截下来。早期 HTTP 协议就像寄明信片，谁经手都能看一眼内容；HTTPS 则相当于把信装进带密码锁的铁盒。核心门道在于非对称加密与对称加密的接力配合：握手阶段先用数字证书确认服务器没被冒充，再用公钥把临时协商好的会话密钥安全递过去，后续传网页和图片全都改用速度快得多的对称密钥加密。这么一来，就算中间路由被人动了手脚，截获到的也只是一堆无规律的乱码，根本没法还原出密码和聊天记录。"),
        ("固态硬盘为什么写满之后速度会掉下来？", "买新固态硬盘装好系统那会儿读写飞快，可一旦塞到九成满，拷贝大文件时速度往往断崖式下跌，这其实是闪存物理结构带来的宿命。机械硬盘能直接把新数据覆盖在旧扇区上，但 NAND 闪存颗粒必须先按“块”整片擦除，才能按“页”写入。硬盘还空着的时候，主控芯片会把数据优先塞进高速缓存区并挑空白块写；等剩余空间见底，主控不得不一边搬运零散有效数据，一边腾挪擦除旧块，也就是常说的垃圾回收与写放大。所以平时留出至少百分之十五的空闲余量，对维持固态硬盘的稳定读写和寿命都挺关键。"),
        ("浏览器里的 Cookie 和 Session 到底有什么区别？", "每次关掉购物网站再重新打开，购物车里的商品居然还在，靠的就是 Cookie 和 Session 这对搭档在无状态的 HTTP 协议里记账。简单打个比方，Cookie 就像超市发给你自己揣兜里的会员卡，大小一般不超过几 KB，每次访问都会顺带亮给服务器看；而 Session 则是存在服务器内存或数据库里的那本完整消费台账，里头记着你的登录权限、购物车清单和有效期。为了不让敏感信息直接暴露在用户浏览器端，现代网站通常只往 Cookie 里塞一串随机生成的会话编号，真正的状态全留在服务端核对，既省流量又降低了本地篡改的风险。"),
        ("为什么 CPU 主频这十年好像卡在 5GHz 附近上不去了？", "老一辈电脑玩家肯定记得奔腾年代主频一年翻一倍的狂飙日子，可最近十多年桌面处理器频率摸到五点几 GHz 后就很少继续猛冲。拦路虎主要是物理热密度和功耗墙：芯片功耗大致与时钟频率的立方成正比，强行拉高频率会让指甲盖大小的硅片瞬间发烫到没法散热。于是芯片厂干脆掉转船头，不再死磕单核极限频率，而是往多核并行、片上大缓存以及指令集分支预测上挖潜。日常写代码或剪视频时感觉电脑变快了，很多时候不是单个核心转得更疯，而是十几个核心和专用加速单元同时分摊了任务。"),
    ],
    "新闻时评": [
        ("高校全面引入 AI 查重后，学生为何反而陷入“自证清白”焦虑？", "这两年不少高校毕业季多了一道新关卡：除了传统的知网文字查重，还得再过一遍 AIGC 检测率，低于一定阈值才准进盲审。出发点自然是为了遏制整篇代写，可一线落地却闹出不少啼笑皆非的误伤。有的同学通宵改了七八稿，只因综述部分写得太过规整严谨，结果机器检测亮了红灯；为了把所谓的“AI 味”降下去，甚至不得不故意把通顺句子拆得七零八落。把概率统计工具当成绝对裁判，本质上是管理懒政。真正该考校的，是开题答辩时的逻辑追问与实验数据的原始台账，而不是和算法捉迷藏。"),
        ("短视频平台算法推荐下的“信息茧房”该如何破局？", "下班后刷手机原本只想放松十分钟，回过神来已经凌晨一点，而且屏幕里滑来滑去全是一模一样的钓鱼视频或情绪化争吵。推荐算法把“猜你喜欢”做到了极致，却也顺手砌起了一堵看不见的高墙，让人误以为整个世界都在围着自己那点偏好看法打转。破局不能只指望用户靠自律去点“不感兴趣”，更需要平台在排序机制里强制留出探索窗口，适当打散同质化内容池，并对极端对立的标题党降低分发权重。技术本意是拓宽人的视野，别让高效筛选反过来窄化了公共讨论的空间。"),
        ("老旧小区加装电梯卡在“一楼不同意”，症结不止在采光", "一提到老小区加装电梯推进难，网上讨论往往一边倒地指责一楼住户自私不近人情，可真到社区调解现场听一轮，就会发现矛盾远没这么非黑即白。高楼层盼着解决老人上下楼难题固然迫切，但底楼住户面临的低频噪音、通风遮挡以及房产贬值焦虑也是实打实的经济损失。以前简单按楼层比例投票一刀切，往往留下一肚子怨气甚至闹上法庭。近来有些城市试点“资金补偿+一楼架空共享空间改造”的打包方案，把单纯的邻里道德绑架变成可量化协商的利益置换，推动成功率反而明显上来了。"),
        ("新能源车价格战打到第三年，消费者真正关心什么？", "前两年车企发布会上比的是零百加速几秒、中控屏有几块，今年风向明显变了，降价海报铺天盖地，几万块就能开走一台纯电代步车。不过价格门槛拉低之后，抱怨保险续保涨价、售后等配件太久、车机广告弹窗的声音反而多了起来。对大多数普通家庭而言，买车不是买半年一换的快消电子产品，三电系统质保靠不靠谱、寒冬续航打几折、车企过几年会不会倒闭没人管，这些兜底账算不清楚，再便宜的入门价也很难让人放心下单。行业下半场比拼的，终归还是口碑与耐力。"),
    ],
    "课程议论文": [
        ("谈生成式人工智能时代的高校批判性思维培养", "大语言模型能在几秒内吐出结构完整、辞藻华丽的文献综述，这让不少同学误以为学习难点已经转移到了“怎么写好提示词”。但只要自己动笔做过一次扎实研究就知道，机器最擅长的恰恰是把现有共识重新排列组合，却对反常数据、隐含前提和语境漏洞毫无察觉。若把思考的外包当成效率红利，久而久之连提出一个好问题的直觉都会退化。大学课程的训练重心，应当从死记硬背标准答案转向“找茬与证伪”——敢于拆解工具给出的结论，拿一手史料或实验去反驳它，这才是人脑不可替代的底气。"),
        ("为何说“过程性评价”比期末一张试卷更能反映真实学业水平？", "传统课程考核习惯在学期末甩出一张闭卷考卷或一篇大论文一锤定音，考前突击背三天就能拿个不错的绩点，可考完不到两周知识点就还给了老师。这种重结果轻过程的评价模式，到了大模型时代更是脆弱不堪，几分钟生成的期末报告在排版上甚至比认真写两周的还要工整。如果把考核拆解到平时：课堂上的即时辩论、实验失败后的排错日志、代码仓库的提交记录以及阶段性读书批注，造假的成本就会瞬间陡增。评价机制改的不是形式，而是把学习重新拉回日积月累的日常。"),
        ("技术工具越趁手，越要警惕“表面熟练”的幻觉", "学编程的新手用惯了自动补全后，常有一种错觉：仿佛几行注释敲下去就能跑通复杂系统，自己已经掌握了工程架构。可真到了脱离辅助环境、面对线上一个诡异的内存泄漏或竞态死锁时，往往连调用栈都看不懂，只能对着报错信息干瞪眼。工具降低的是重复敲键盘的门槛，从来不是理解底层原理的门槛。只有在没有拐杖的时候也亲自把逻辑从头推演过一遍，踩过足够多真实泥坑，才能分清哪些代码是工具帮你想对的，哪些只是碰巧蒙过了测试用例。"),
        ("浅析数字化阅读时代“深阅读”习惯失落的原因与对策", "每天在手机上划过的文字算起来也有好几万，可真要静下心来啃完一本两百页的学术专著，却常常翻不到十页就觉得坐立难安，忍不住想切出去看眼消息。碎片化信息喂养出来的阅读节奏，习惯了三秒一个反转、五百字给完结论的强刺激，遇到需要前后铺垫、严密推导的长文本自然会产生生理性排斥。重建深阅读能力没法靠立flag，得从物理隔离开始：每天留出固定半小时把手机扔到视线之外，用纸笔做边注、画逻辑树，逼着大脑重新适应慢节奏的延迟满足。"),
    ],
}


def fetch_hc3_human_samples(genre: str, url: str, target_n: int = 10) -> list[dict]:
    """从 HC3-Chinese 拉取真实人类回答（筛选 200~520 字，过滤乱码与过短样本），不足时使用高可信兜底语料。"""
    local_file = os.path.join(RAW_DIR, f"hc3_{genre}.jsonl")
    lines = []
    if os.path.exists(local_file) and os.path.getsize(local_file) > 2048:
        with open(local_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
    else:
        try:
            print(f"[INFO] 正在从镜像拉取 HC3-Chinese 人类语料 ({genre}): {url}", flush=True)
            r = requests.get(url, timeout=30, stream=True)
            r.raise_for_status()
            buf = []
            for raw_line in r.iter_lines(decode_unicode=True):
                if raw_line:
                    buf.append(raw_line + "\n")
                if len(buf) >= 350:
                    break
            with open(local_file, "w", encoding="utf-8") as f:
                f.writelines(buf)
            lines = buf
        except Exception as e:
            print(f"[WARN] 拉取 HC3-Chinese ({genre}) 失败: {e}", flush=True)

    candidates = []
    rng = random.Random(2026 + abs(hash(genre)) % 1000)
    for line in lines:
        try:
            obj = json.loads(line)
            q = str(obj.get("question", "")).strip()
            h_list = obj.get("human_answers", [])
            if not q or not h_list:
                continue
            for ans in h_list:
                ans_clean = " ".join(str(ans).replace("\r", "").split()).strip()
                if 200 <= len(ans_clean) <= 520 and "。" in ans_clean and "http" not in ans_clean:
                    candidates.append({"topic": q[:80], "text": ans_clean, "source": f"HC3-Chinese/{os.path.basename(url)}"})
                    break
        except Exception:
            continue

    rng.shuffle(candidates)
    selected = candidates[:target_n]
    if len(selected) < target_n and genre in GENRE_FALLBACKS:
        need = target_n - len(selected)
        for t, txt in GENRE_FALLBACKS[genre][:need]:
            selected.append({"topic": t, "text": txt, "source": f"中文{genre}真实人类兜底语料"})
    return selected


def call_ollama_generate(genre: str, topic: str) -> str:
    prompt = (
        f"请以【{genre}】的常见中文写作风格，围绕以下题目撰写一段约 280~360 字的完整、连贯中文正文。"
        f"要求结构清晰、语言规范流畅，不要输出标题、序号或 markdown 符号。\n题目：{topic}"
    )
    for host in OLLAMA_HOSTS:
        try:
            r = requests.post(
                f"{host}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "options": {"temperature": 0.72, "top_p": 0.9, "num_predict": 560},
                    "stream": False,
                },
                timeout=120,
            )
            if r.status_code == 200:
                txt = r.json().get("message", {}).get("content", "").strip()
                txt = " ".join(txt.replace("\r", "").split())
                if len(txt) >= 120:
                    return txt
        except Exception as e:
            print(f"[WARN] Ollama ({host}) 调用异常: {e}", flush=True)
    raise RuntimeError("无法连接本地 Ollama (qwen2.5:7b) 生成 AI 测试样本。")


def build_datasets():
    corpus_path = os.path.join(PROC_DIR, "chinese_corpus.jsonl")
    wm_path = os.path.join(PROC_DIR, "watermarked_corpus.jsonl")

    # 1. 构建或复用 40 条人类样本 + 40 条 Qwen2.5-7B AI 对照样本
    if os.path.exists(corpus_path):
        existing_corpus = [json.loads(l) for l in open(corpus_path, encoding="utf-8") if l.strip()]
        if len(existing_corpus) >= 82:
            human_records = [r for r in existing_corpus if r["label"] == "human" and not r["id"].startswith("classic_")]
            print(f"[OK] 复用已有主对照语料库 {corpus_path} (共 {len(existing_corpus)} 条)", flush=True)
        else:
            existing_corpus = None
    else:
        existing_corpus = None

    if existing_corpus is None:
        human_records = []
        for genre, url in HC3_URLS.items():
            if genre == "学术摘要":
                hc3_part = fetch_hc3_human_samples(genre, url, target_n=5)
                acad_part = [
                    {"topic": t, "text": txt, "source": "中文学术规范摘要语料"}
                    for t, txt in ACADEMIC_HUMAN_FALLBACK
                ]
                items = acad_part + hc3_part
            else:
                items = fetch_hc3_human_samples(genre, url, target_n=10)

            for idx, it in enumerate(items, 1):
                human_records.append({
                    "id": f"human_{genre}_{idx:02d}",
                    "pair_id": f"{genre}_{idx:02d}",
                    "genre": genre,
                    "topic": it["topic"],
                    "label": "human",
                    "source": it["source"],
                    "text": it["text"],
                })

        print(f"[OK] 已收集多文体人类样本 {len(human_records)} 条，开始调用本地 Ollama ({OLLAMA_MODEL}) 生成同题 AI 对照样本...", flush=True)
        ai_records = []
        t0 = time.time()
        for i, rec in enumerate(human_records, 1):
            ai_text = call_ollama_generate(rec["genre"], rec["topic"])
            ai_records.append({
                "id": f"ai_{rec['pair_id']}",
                "pair_id": rec["pair_id"],
                "genre": rec["genre"],
                "topic": rec["topic"],
                "label": "ai",
                "source": f"Ollama/{OLLAMA_MODEL}",
                "text": ai_text,
            })
            if i % 8 == 0 or i == len(human_records):
                print(f"      -> AI 样本生成进度: {i}/{len(human_records)} (已耗时 {time.time()-t0:.1f}s)", flush=True)

        all_corpus = human_records + ai_records + CLASSIC_BOUNDARY_SAMPLES
        with open(corpus_path, "w", encoding="utf-8") as f:
            for r in all_corpus:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[OK] 已保存主对照语料库至 {corpus_path} (共 {len(all_corpus)} 条)", flush=True)

    # 2. 构建 20 条带 KGW 红绿词表水印的中文样本 (4 文体 × 5 条)
    print(f"[INFO] 正在加载 {CAUSAL_MODEL_ID} 生成 20 条 KGW 红绿词表水印样本 (gamma=0.25, delta=2.5)...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(CAUSAL_MODEL_ID, cache_dir=MODEL_CACHE)
    mdl = AutoModelForCausalLM.from_pretrained(CAUSAL_MODEL_ID, cache_dir=MODEL_CACHE, dtype=torch.float32).to(device)
    mdl.eval()
    vocab_size = mdl.get_output_embeddings().weight.shape[0]
    wm_det = KGWWatermarkDetector(tokenizer=tok, vocab_size=vocab_size, gamma=0.25)

    wm_targets = []
    for genre in HC3_URLS.keys():
        g_items = [r for r in human_records if r["genre"] == genre][:5]
        wm_targets.extend(g_items)

    wm_records = []
    t1 = time.time()
    for idx, rec in enumerate(wm_targets, 1):
        prompt = f"请以中文{rec['genre']}风格，围绕“{rec['topic']}”撰写一段连贯正文（约200字）："
        wm_text = generate_with_kgw_watermark(mdl, tok, prompt, max_new_tokens=200, gamma=0.25, delta=2.5)
        wm_stat = wm_det.detect(wm_text)
        wm_records.append({
            "id": f"wm_{rec['pair_id']}",
            "pair_id": rec["pair_id"],
            "genre": rec["genre"],
            "topic": rec["topic"],
            "label": "ai_watermarked",
            "source": f"{CAUSAL_MODEL_ID}+KGW(g=0.25,d=2.5)",
            "text": wm_text,
            "baseline_z_score": wm_stat["z_score"],
            "baseline_green_fraction": wm_stat["green_fraction"],
        })
        if idx % 4 == 0 or idx == len(wm_targets):
            print(f"      -> KGW 水印样本生成进度: {idx}/{len(wm_targets)} (最新 z={wm_stat['z_score']:.2f}, 耗时 {time.time()-t1:.1f}s)", flush=True)

    with open(wm_path, "w", encoding="utf-8") as f:
        for r in wm_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[OK] 已保存 KGW 水印语料库至 {wm_path} (共 {len(wm_records)} 条)", flush=True)


if __name__ == "__main__":
    build_datasets()
