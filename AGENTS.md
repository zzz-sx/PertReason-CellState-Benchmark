# 项目级工作规则

- 每次开始先阅读 README.md、docs/project/PROJECT_STATUS.md、docs/project/DECISIONS.md 和 docs/project/NEXT_SESSION.md。
- 已确认的实验定义按 DEC 编号执行。改科研算法前说明原因、对照和影响，取得需要的决策后再修改。
- 保持原始交接包和原始数据不可变。迁移、别名和映射都以可追溯的独立工件管理。
- 使用 pre 表达、已知干预、查询目标和独立外部证据构建输入。严禁将干预后表达或当前测试真值用于模型输入与图检索。
- API Key 只从安全环境注入。严禁出现在代码、配置、日志或 Git 历史中。未经用户许可，不启动大规模付费 API 实验。
- 映射逐项注明来源、证据和冲突。未知信息写 unknown 或待确认，禁止伪造覆盖、推理或实验结果。
- 修改代码后执行相应测试。非模型检验应优先离线进行。
- 每次完成任务后更新 PROJECT_STATUS、TODO、CHANGELOG 和 NEXT_SESSION。新增科研决策更新 DECISIONS，实际运行实验后更新 EXPERIMENT_LOG。
- 学习文档须与实际代码一致。只记录用户明确确认的掌握情况。
