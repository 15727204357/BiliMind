# BiliMind 历史检索评测

| 记录 | 样本与出处 |
| --- | --- |
| [原始 v2 结果](retrieval_result_v2_original.json) | 从历史提交 `55b4d74435d614575e260c84bc8ee0a6b53c33a5` 原样归档。[v2 题集](retrieval_ground_truth_v2.json) 有 28 题，其中 27 道正样本，与原始结果的分母一致。 |
| [后续以 v2 文件名保存的结果](retrieval_result_v2.json) | 结果记录了 52 道正样本，保留该报告及其原文件名。文件名本身不能确定这次运行使用的题集。 |
| [v3 结果](retrieval_result_v3.json) | [v3 题集](retrieval_ground_truth_v3.json) 有 55 题，其中 52 道正样本、3 道证据缺失题。 |

历史结果中的 `recall_at_k` 统计 Top K 内至少命中一个标注片段的题目比例，按常用术语是 Hit@K。历史 v2 脚本使用时间锚点命中区间的判定，原始 JSON 里的字段名为 `temporal_iou`，v3 脚本改用 `temporal_hit_rate`。这些报告不提供生成端到端的拒答准确率。

[检索评测脚本](../../scripts/eval_retrieval.py)
