# BiliMind 项目经历 —— 按秋招简历模板模式

---

**BiliMind · 视频理解 Agent**（github.com/xxx/BiliMind）

**技术栈：** `Python`、`FastAPI`、`SQLite`、`ChromaDB`、`FFmpeg`、`React`、`Vite`、`TypeScript`

**项目简介：** 一个面向长视频内容理解的本地优先 Video Agent，支持长视频稳定接入、时序多模态融合、结构化笔记生成与可溯源问答，让用户跳过冗长观看、直接获取知识。

- 并行执行 **ASR 转写**与 **VLM 关键帧提取**，按时间轴融合语音、字幕与关键帧文本构建多模态上下文、按知识段落配图生成图文笔记，经 LLM-as-Judge 逐段评测忠实度达 **92%（49/53）、零幻觉**；
- 构建 **向量 + 关键词混合检索**，片段携带「来源视频 + 时间戳 + 相关度」，强制只基于片段作答，自建 55 题评测集测得 **Recall@5 0.904、MRR@5 0.582**；
- 基于 **线程池队列**并发处理多个视频任务，每个视频独立走完转写 / 摘要 / 笔记流程，A 视频在摘要时 B 视频已开始转写，4 视频端到端延迟从 **221.8s 降至 68.5s**（加速 3.24x）；
- 设计 **单轮意图路由 + 动态步骤规划**，将查询分流为内容问答 / 系统指令 / 视频任务三类，按意图动态编排语义检索、上下文构建等工具链；
- 编排 **视频理解状态机**，多个视频各自并行完成转写与笔记后，再经「审阅定大纲 → 写作生成」两轮串行聚合成文档；状态 checkpoint 落库、重启后断点续跑；

---

## 证据清单（自用）

| 指标 | 数值 | 来源 |
|---|---|---|
| 忠实度 | 92%（49/53）、零幻觉 | faithfulness_all_videos_result.md |
| Recall@5 / MRR@5 | 0.904 / 0.582 | eval_retrieval.py（55 题） |
| 异步延迟 | 221.8s → 68.5s（3.24x） | benchmark_real_videos.py 实测 |
| 意图路由 | content/system/task 三类 | rag_service.py `_detect_intent` |
| 状态机 | waiting_tasks→review→writing→completed | job_coordinator.py |
