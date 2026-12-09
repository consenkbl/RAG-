# RS-12 知识图谱优化说明

## 当前不足

1. 原图谱实体类型偏向操作步骤，缺少 Specification、Limit、Range、Port、Indicator 等结构化事实类型。
2. 表格中的量程、分辨率、精确度、最大输入、电池判断阈值依赖 LLM 抽取，稳定性不足。
3. 实体名最长 15 字的约束会截断长规格值，例如 “10A250V快速熔断保险丝(最多每15分钟，需时30秒)”，导致对齐和 Neo4j 命中不稳定。
4. 用户评估问题常问数字阈值和对比判断，这类事实如果没有明确图谱节点，容易只靠向量召回或外部 Web 内容回答。

## 优化方案

在 `knowledge/processor/import_process/nodes/kg_graph_node.py` 中保留 LLM 抽取，同时增加规则补充抽取：

- 从 HTML 表格抽取最大输入限制、规格量程、电池好/弱/坏阈值。
- 从技术指标行抽取操作/储存温湿度、保险丝规格、蜂鸣阈值、二极管测试电流和开路电压。
- 从操作段落抽取表笔端口关系和二极管/蜂鸣测试结果。
- 新增实体类型 `Specification`、`Limit`、`Range`、`Port`、`Indicator`。
- 新增关系类型 `HAS_SPEC`、`HAS_LIMIT`、`HAS_RANGE`、`USES_PORT`、`HAS_RESULT`。

## 评估问题

`qa.csv` 中的问题专门覆盖原图谱薄弱区域：最大输入限制、环境判断、电池阈值、蜂鸣/二极管结果、保险丝规格。

## 验证方式

运行：

```bash
python -m unittest knowledge.test.import.test_rs12_rule_graph
```

测试会对比仅有少量 LLM 样例实体时的覆盖情况和合并规则抽取后的覆盖情况，确认关键事实从缺失变为可被图谱实体/关系覆盖。
