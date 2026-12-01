"""构建 retrieval ground truth v3：在 v2 基础上新增 4 个大模型技术视频的标注。

新视频（别名 -> video_id）：
- t1 transformer  = e5a58753976b412392990758b43326d9  (Transformer到底是个啥)
- t2 kv_cache    = 9e2672135bff4677b1ca3259d9358f90  (到底什么是KV Cache)
- t3 prompt_cache= 9b4c7be035c64674a03249465e9486f5  (Prompt Cache到底是啥)
- t4 mha         = c32bbb3a983f4d5ea954fee9112f38f7  (100万上下文 MHA/MQA/GQA/MLA/DSA/CSA)

每个视频的顶层章节（timeline）序号，即 gold_chunks 里 chapter 的 segment_order：
t1 transformer: 1技术演进痛点 2注意力核心思想 3QKV机制 4多头+位置编码 5FFN+残差 6Encoder-Decoder 7总结
t2 kv_cache:    1Transformer回顾 2重复计算问题 3KV Cache原理 4为何只缓存K/V 5优势与局限
t3 prompt_cache:1API价格+缓存 2前缀缓存原理 3与KV Cache辨析 4Agent实践 5总结
t4 mha:         1背景+回顾 2预填充/解码+KV局限 3MHA/MQA/GQA 4MLA 5DSA 6CSA 7总结
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2_PATH = ROOT / "docs" / "eval" / "retrieval_ground_truth_v2.json"
OUT_PATH = ROOT / "docs" / "eval" / "retrieval_ground_truth_v3.json"

v2 = json.loads(V2_PATH.read_text(encoding="utf-8"))

VIDEO_IDS = {
    "v1": "34e4e41a489f48a7980cbdf81be5d7aa",
    "v2": "05ff1fe9cf3d4c5c940d31bb967ef752",
    "t1": "e5a58753976b412392990758b43326d9",  # transformer
    "t2": "9e2672135bff4677b1ca3259d9358f90",  # kv_cache
    "t3": "9b4c7be035c64674a03249465e9486f5",  # prompt_cache
    "t4": "c32bbb3a983f4d5ea954fee9112f38f7",  # mha
}

# 新标注：每个 item 包含 question / category / gold_chunks / gold_interval / nugget
# gold_chunks: [{"video": "tN", "index_type": "chapter", "segment_order": N}]
# 时间区间基于章节 timeline 的 start 到下一章 start（视频末尾取 duration）
new_items = [
    # ============ t1 Transformer ============
    {
        "question": "Transformer 诞生之前，从 N-gram 到 LSTM 的技术路线遇到了哪些无法解决的问题？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t1", "index_type": "chapter", "segment_order": 1}],
        "gold_interval": [0.0, 134.0],
        "nugget": "N-gram 只会统计词频、不懂语义；词向量把词映射为高维数字但仍需神经网络；前馈网络只能看固定长度、远距离看不到；RNN 有记忆但长期记忆差；LSTM 加了长期记忆通道和门控，但仍有两大问题：①必须串行逐 token 计算、无法并行导致长输入效率低；②距离远的两个 token 交换信息仍需经过中间 token 一步步传递。",
    },
    {
        "question": "注意力机制（attention）最核心的思想是什么？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t1", "index_type": "chapter", "segment_order": 2}],
        "gold_interval": [134.0, 307.0],
        "nugget": "让每个 token 都能直接查看其他所有 token，判断其他 token 对自己有多重要，然后按权重重点读取重要 token 的信息并融合，不再像 RNN 那样逐 token 串行传递信息；中间隔一个还是 100 个 token 都能直接建立联系。",
    },
    {
        "question": "Q、K、V 三个向量分别代表什么含义？它们是怎么从词向量得到的？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t1", "index_type": "chapter", "segment_order": 3}],
        "gold_interval": [307.0, 600.0],
        "nugget": "Q（query）表示'我想找什么'；K（key）表示'我这里大概有什么'用于和 Q 匹配；V（value）表示'我真正携带的信息'用于被读取。它们都是通过把原始词向量分别经过三次不同的线性变换得到的，变换参数由训练学习，无需手工设计。Q 与 K 做点积得到分数，越大越匹配，再经 softmax 转成权重，最后用权重加权 V 求和。",
    },
    {
        "question": "为什么要用多头注意力？位置编码解决的是什么问题？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t1", "index_type": "chapter", "segment_order": 4}],
        "gold_interval": [600.0, 848.0],
        "nugget": "一句话里同时存在指代、修饰、语法、语义等多种关系，一套 QKV 难以兼顾，所以用多组 QKV 并行计算（多头注意力，原始 Transformer 用 8 个头），让不同头关注不同关系，最后拼接结果。位置编码是因为并行计算丢失了 token 的先后顺序信息，需在词向量上叠加位置信息（原始用正弦余弦函数生成），word embedding 给语义、位置编码给顺序。",
    },
    {
        "question": "前馈神经网络（FFN）和注意力机制的分工有什么不同？残差连接为什么能缓解梯度消失？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t1", "index_type": "chapter", "segment_order": 5}],
        "gold_interval": [848.0, 1148.0],
        "nugget": "注意力负责让 token 之间交换信息（把线索拿回来），FFN 负责对每个 token 已有的信息做组合分析（思考加工），一个负责交流一个负责思考。残差连接把输入 X 直接加到输出上（Y=F(X)+X），为反向传播提供一条导数恒为 1 的捷径，即使 F 路径梯度被削弱也能继续前传，从而缓解深层网络的梯度消失问题。",
    },
    {
        "question": "Transformer 里掩码自注意力（masked self-attention）和交叉注意力（cross-attention）分别在什么场景下使用？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t1", "index_type": "chapter", "segment_order": 6}],
        "gold_interval": [1148.0, 1325.0],
        "nugget": "掩码自注意力用于解码器（decoder）生成时：训练时正确答案已存在，为防止'偷看未来'，把后面位置注意力分数改成极小值、softmax 后权重趋近 0 实现遮罩，只能看自己和前面的 token。交叉注意力用于解码器读取编码器（encoder）内容：解码器拿自己的 Q 去查询编码器输出的 K 和 V，从而知道原文说了什么。",
    },
    {
        "question": "按时间顺序，Transformer 视频是如何一步步引出各个机制的？（从自注意力到交叉注意力的演进脉络）",
        "category": "temporal",
        "gold_chunks": [{"video": "t1", "index_type": "chapter", "segment_order": 7}],
        "gold_interval": [1325.0, 1455.0],
        "nugget": "视频末尾整体回顾：LSTM 串行传递问题 → 让每个 token 直接查看其他 token（自注意力）→ token 需要 QKV 发起查询/匹配/传递信息 → 多关系需要多头注意力 → 并行丢顺序需要位置编码 → 信息拿回后需要 FFN 加工 → 网络深了需要残差连接 → 生成不能偷看未来需要掩码自注意力 → 翻译模型解码器要读编码器需要交叉注意力。",
    },
    {
        "question": "Transformer 视频里有没有讲怎么训练一个具体的模型、或者怎么部署上线？",
        "category": "abstention",
        "gold_chunks": [],
        "gold_interval": None,
        "nugget": "视频只讲解 Transformer 的原理和架构组件，不涉及具体训练流程、代码实现或部署上线，正确答案应为'没有讲到'或拒绝回答。",
    },

    # ============ t2 KV Cache ============
    {
        "question": "如果不做任何优化，生成式大模型每生成一个新 token 时为什么会重复计算？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t2", "index_type": "chapter", "segment_order": 2}],
        "gold_interval": [135.0, 205.0],
        "nugget": "每生成一个新 token，最笨的办法是把所有历史 token 重新送进模型，第一层重新算所有 token 的 QKV、重新做 attention 得到 O、再跑 FFN，第二层直到最后一层再来一遍；每生成一个 token 都要从头再来一遍，历史 token 的计算其实是重复的。",
    },
    {
        "question": "KV Cache 的核心原理是什么？它是如何工作的？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t2", "index_type": "chapter", "segment_order": 3}],
        "gold_interval": [205.0, 342.0],
        "nugget": "第一次处理历史 token 时，把每一层产生的 K 和 V 保存下来；新 token 到来后，只计算新 token 自己的 Q/K/V，用新 token 的 Q 去查询该层已缓存的历史 K，再读取对应的历史 V 加权求和得到新 token 的 O，只需为新 token 跑一次 FFN。历史 token 不再重新穿过整个 Transformer，大幅减少重复计算（空间换时间）。",
    },
    {
        "question": "为什么 KV Cache 只缓存 K 和 V，而不缓存 Q？为什么不缓存注意力输出 O？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t2", "index_type": "chapter", "segment_order": 4}],
        "gold_interval": [342.0, 467.0],
        "nugget": "Q 是当前 token 发起查询时的一次性用品，算出 O 后任务就完成，未来没有谁会再拿旧 Q 查询一次，用完可扔；K 和 V 代表可供未来匹配和读取的信息，有复用价值所以要留。O 是特定 token 站在自己查询视角得到的聚合结果，而新 token 需要的是原始的 K 和 V 来独立计算自己的注意力权重，所以缓存的是 attention 计算之前的 K 和 V 而不是 O。",
    },
    {
        "question": "为什么说 KV Cache 靠的是'掩码自注意力规定历史 token 看不到未来'这一前提？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t2", "index_type": "chapter", "segment_order": 3}],
        "gold_interval": [205.0, 342.0],
        "nugget": "生成式大模型用掩码自注意力，每个 token 只能看到自己和前面的内容、看不到后面，所以新 token（如'鹦鹉'）出现后不会改变历史 token（如'虎皮'）原本能看到的输入关系，历史 token 的 attention 结果 O 和 FFN 结果都不变，因此可以被缓存复用。",
    },
    {
        "question": "KV Cache 能省下哪些计算？它又带来了什么新的局限？",
        "category": "aggregation",
        "gold_chunks": [{"video": "t2", "index_type": "chapter", "segment_order": 5}],
        "gold_interval": [467.0, 769.0],
        "nugget": "省下的不仅是历史 token 的 K/V 线性变换，还包括历史 token 的 Q 不用重算、attention 不用重算、O 不用重算、FFN 不用重算、甚至后面几十层的整条计算路径都不用重跑，真正需要完整穿过几十层 Transformer 的只有新 token。局限是缓存爆炸（每层都有 KV Cache，几十上百层后百万上下文存储空间庞大）且计算量仍巨大（两两 token 注意力计算仍天文数字），光有 KV Cache 还不够。",
    },
    {
        "question": "KV Cache 视频里有没有讲 Prompt Cache 和它是什么关系？",
        "category": "open_ended",
        "gold_chunks": [{"video": "t2", "index_type": "chapter", "segment_order": 5}],
        "gold_interval": [467.0, 769.0],
        "nugget": "KV Cache 视频结尾只预告'下一期来揭晓形形色色的注意力计算'，未直接讲 Prompt Cache；但结尾提到'光有 KV Cache 还不够，需要新办法'，可为下一期 Prompt Cache 视频埋下伏笔。判定为 open_ended（合理引申可接受）。",
    },

    # ============ t3 Prompt Cache ============
    {
        "question": "Prompt Cache（前缀缓存）解决的是什么问题？它的本质是什么？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t3", "index_type": "chapter", "segment_order": 2}],
        "gold_interval": [63.0, 187.0],
        "nugget": "解决跨请求的重复计算：多次请求中系统提示词、饲养手册等前缀部分一字不差，但每次都要从头重新计算一遍 KV。本质是 KV Cache 的跨请求版本，把相同前缀的 KV 跨请求保存下来、下次直接复用，缓存的是这段文字算出来的 K 和 V 而非文字本身。",
    },
    {
        "question": "为什么 Prompt Cache 只能缓存'前缀'，而不能缓存中间的某一段？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t3", "index_type": "chapter", "segment_order": 2}],
        "gold_interval": [63.0, 187.0],
        "nugget": "因为因果（掩码）注意力下，一个 token 的 K/V 只取决于它自己及前面所有 token，后面内容影响不到它；只要两次请求开头部分一字不差，前缀的 K/V 就完全相同。若中间某个 token 变了一个字，从那个位置往后的所有缓存全部作废，所以只能命中'从第一个 token 开始完全相同'的那段前缀。",
    },
    {
        "question": "Prompt Cache 和 KV Cache 的联系和区别是什么？",
        "category": "aggregation",
        "gold_chunks": [{"video": "t3", "index_type": "chapter", "segment_order": 3}],
        "gold_interval": [187.0, 249.0],
        "nugget": "联系：缓存的是同一种东西——每一层历史 token 的 K 和 V。区别有三点：①作用范围不同，KV Cache 管一次请求内部（生成第 8 个 token 复用前 7 个结果），Prompt Cache 管不同请求之间（复用上次请求开头）；②省的地方不同，KV Cache 省 decode 让吐字更快，Prompt Cache 省 prefill 让首字更快；③谁来管怎么收费不同，KV Cache 是推理引擎内部事用户无感，Prompt Cache 要服务器存一段时间、是厂商明码标价的功能。",
    },
    {
        "question": "在 Agent 开发中，为了让 Prompt Cache 命中率最大化，视频给了哪几条实践建议？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t3", "index_type": "chapter", "segment_order": 4}],
        "gold_interval": [249.0, 507.0],
        "nugget": "四条建议：①拼接后靠前的部分（系统提示词/工具定义/历史消息）每次保持完全一致，系统提示词里不要塞用户 id、随机数、时间戳等每次变的内容；②工具定义不要动（它是前缀地基，顺序变会导致缓存全部失效，列表要保持稳定）；③历史消息只追加不修改、不要做滑动窗口式裁剪；④上下文压缩要想清楚代价、不要太频繁，攒到一定长度再做一次大压缩并保持新前缀稳定。",
    },
    {
        "question": "为什么'上下文短一点'不一定更省钱？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t3", "index_type": "chapter", "segment_order": 4}],
        "gold_interval": [249.0, 507.0],
        "nugget": "作者曾用滑动窗口截断超长工具参数/结果以缩短上下文，结果前缀不断失效、缓存命中率低、账单反而高；取消裁剪后上下文虽更长，但绝大部分命中缓存，实际花费反而下降。因为前缀稳住了，长一点反而更便宜。",
    },
    {
        "question": "Prompt Cache 视频里有没有讲如何量化模型、或者如何做模型蒸馏压缩？",
        "category": "abstention",
        "gold_chunks": [],
        "gold_interval": None,
        "nugget": "视频只讲 Prompt Cache 的原理和 Agent 开发中提升缓存命中率的实践，不涉及模型量化、蒸馏或压缩，正确答案应为'没有讲到'或拒绝回答。",
    },

    # ============ t4 MHA 系列 ============
    {
        "question": "为什么上下文越长，大模型越容易'降智'（犯糊涂）？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t4", "index_type": "chapter", "segment_order": 1}],
        "gold_interval": [0.0, 116.0],
        "nugget": "注意力计算量随 token 数量平方增长（10 个 token 两两匹配 100 次，100 万 token 就是 1 万亿次，还只是一层一个头），且 KV Cache 随上下文增长越来越大直到显存装不下；省钱的技术大多不是白省，压缩会丢信息、挑着看可能漏掉关键信息，上下文越长需要压缩和筛选越多、漏掉关键信息概率越大。",
    },
    {
        "question": "预填充（prefill）和解码（decode）两个阶段分别做什么？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t4", "index_type": "chapter", "segment_order": 2}],
        "gold_interval": [116.0, 218.0],
        "nugget": "prefill（读题）：所有 token 一起冲进 Transformer，每一层给每个 token 算出该层自己的 QKV，一口气读完；decode（写答案）：一个 token 一个 token 往外生成，因为第二个 token 写什么要等第一个写出来才知道，只能逐字来。KV Cache 在 prefill 时把每层 K/V 存起来，decode 时只算新 token 直接查缓存。",
    },
    {
        "question": "MHA、MQA、GQA 三者有什么区别？它们解决的是什么问题？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t4", "index_type": "chapter", "segment_order": 3}],
        "gold_interval": [218.0, 420.0],
        "nugget": "解决 KV 副本太多的问题（减少缓存的套数）。MHA（多头注意力）每个头配一套独立 KV，最豪华但最占地方；MQA（多头查询注意力）所有头共享一套 KV，砍得狠、省显存但可能损失表达能力；GQA（分组查询注意力）是折中，几个头一组共用一套 KV，在性能和效率间平衡。三者砍的都是 KV 的份数。",
    },
    {
        "question": "MLA（多头潜在注意力）是如何压缩 KV 的？它和 MQA 有什么本质区别？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t4", "index_type": "chapter", "segment_order": 4}],
        "gold_interval": [420.0, 600.0],
        "nugget": "MLA 用训练出来的线性变换把 token 的向量压成一个很短的向量（latent 潜在表示），缓存里只存这个短向量；使用时再用一组训练出来的线性变换把短向量重新展开成各头需要的 K 和 V，每个头有专属展开方式。与 MQA 的区别：MQA 是所有头被迫读取同一份 KV 结果雷同，MLA 是共用同一源头但每个头按自己方式解读，压缩和展开的变换是跟模型一起训练的，能自己学会保留最有用的信息，效果不比传统 MHA 差太多。",
    },
    {
        "question": "DSA（深度稀疏注意力）和 CSA（压缩稀疏注意力）分别如何减少计算量？",
        "category": "aggregation",
        "gold_chunks": [
            {"video": "t4", "index_type": "chapter", "segment_order": 5},
            {"video": "t4", "index_type": "chapter", "segment_order": 6},
        ],
        "gold_interval": [600.0, 848.0],
        "nugget": "DSA 用轻量级检索器（Indexer）先给所有历史位置快速打分初筛，只对 Top-K 高分位置做精确注意力计算（先初筛再精算），Indexer 学的是相关性而非位置、关键是召回率宁可多抓不漏。CSA 在 DSA 基础上先压缩：把连续多个 token 合并成一个压缩条目（Compress Entry），让候选从 100 万降到 25 万，再让 Indexer 挑选，先压缩历史再稀疏筛选。两者区别：MLA 是横着压（把缓存压窄），CSA 是竖着压（把历史压短）。",
    },
    {
        "question": "按时间顺序，MHA 视频是如何从 KV Cache 一步步引出 MQA、GQA、MLA、DSA、CSA 这一整套技术的？",
        "category": "temporal",
        "gold_chunks": [{"video": "t4", "index_type": "chapter", "segment_order": 7}],
        "gold_interval": [848.0, 1040.0],
        "nugget": "视频末尾串联：每生成 token 若历史 KV 都重算太浪费 → KV Cache 算过的别再算 → 历史 KV 缓存越来越大 → MQA/GQA 让多头共用 KV 少存几套 → 每 token 要存的信息仍多 → MLA 压一压让每个存小一点 → 每 token 已瘦但历史有 100 万总量仍大 → DSA 别全看先初筛挑重要的 → 初筛候选仍 100 万 → CSA 先把历史压短再挑着看。",
    },
    {
        "question": "MLA 和 CSA 都涉及'压缩'，它们的压缩方向有什么区别？",
        "category": "retrieval",
        "gold_chunks": [{"video": "t4", "index_type": "chapter", "segment_order": 6}],
        "gold_interval": [727.0, 848.0],
        "nugget": "把历史缓存想象成一张大表格：MLA 是横着压（每个 token 原来很宽、压窄），让每个 token 存的信息变少；CSA 是竖着压（原来 100 万行、多个位置合并成一行），让历史位置数变少。一个压窄缓存、一个压短历史。",
    },
]

# 组装 v3
items = list(v2["items"])
next_id = max(it["id"] for it in items) + 1
for item in new_items:
    item["id"] = next_id
    next_id += 1
    items.append(item)

v3 = {
    "version": 3,
    "description": "BiliMind 视频 Agent 检索评测真值（v3）。在 v2（2 个实习视频、28 题）基础上新增 4 个大模型技术视频（Transformer/KV Cache/Prompt Cache/MHA系列），共 52 题。新增视频覆盖检索/时序/聚合/拒答/开放等类别，主题相邻可测跨视频聚合。",
    "mapping_note": (
        "视频别名→真实video_id：v1=技术岗速成实习路线(9章)=34e4e41a489f48a7980cbdf81be5d7aa；"
        "v2=速成实习实践攻略(14章)=05ff1fe9cf3d4c5c940d31bb967ef752；"
        "t1=Transformer到底是个啥(7章)=e5a58753976b412392990758b43326d9；"
        "t2=到底什么是KV Cache(5章)=9e2672135bff4677b1ca3259d9358f90；"
        "t3=Prompt Cache到底是啥(5章)=9b4c7be035c64674a03249465e9486f5；"
        "t4=100万上下文MHA/MQA/GQA/MLA/DSA/CSA(7章)=c32bbb3a983f4d5ea954fee9112f38f7。"
        "chapter 的 segment_order 对应各视频 timeline 顶层章节序号（从 1 开始）。"
    ),
    "videos": VIDEO_IDS,
    "items": items,
}

OUT_PATH.write_text(json.dumps(v3, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"已生成 {OUT_PATH.name}：共 {len(items)} 题（新增 {len(new_items)} 题）")

# 统计分类
from collections import Counter
cats = Counter(it["category"] for it in items)
print("分类统计:", dict(cats))
