# 钢铁园区源网荷储数据处理方法文献综述

**主题**：钢铁园区源网荷储多源时间序列的离群值检测、缺失值重构与时间序列对齐  
**范围**：叙述性文献综述，不是 PRISMA 系统综述，也不做元分析  
**日期**：2026-06-29  
**项目映射**：`configs/alignment_profiles.yaml`、`configs/anomaly_profiles.yaml`、`configs/missingness_profiles.yaml`

## 1. 研究背景

钢铁园区的源网荷储数据不同于单一智能电表或单一可再生电站数据。园区负荷侧既包含连续生产、轧制、压缩空气、循环水、环保设备、办公与辅助负荷，也包含停炉、检修、换班、需求响应和产线切换等真实生产事件；源侧包含风电、光伏、气象和预测值；网侧包含购电、并网点功率、价格、电压、电流和功率因数；储侧包含荷电状态、充放电功率、效率和约束状态。UCI Steel Industry Energy Consumption 数据集是少数可公开获得的钢铁用电时间序列样本，包含滞后/超前无功、二氧化碳、功率因数、负荷类型等变量，但其规模和变量覆盖仍不足以代表完整钢铁园区源网荷储系统 [R01]。基于该数据集的钢铁用电预测研究说明，钢铁负荷可用机器学习建模，但通常关注预测精度而非数据质量、异常语义或多源对齐 [R02, R03]。

因此，本项目的数据质量层不应把“异常”简单等同于“错误”。时间序列异常检测综述把异常分为点异常、上下文异常和子序列异常，并强调季节性、趋势和多变量依赖会改变异常定义 [R05, R06]。在钢铁园区中，停产、检修、需求响应和极端天气造成的源荷突变可能是高价值事件标签，而不是要删除的坏点。智能电网和工业时序异常检测文献也提示，阈值、统计模型、机器学习模型和深度模型各自依赖不同假设；若缺少工况标签，仅靠无监督分数很难判断“故障、攻击、计量错误、真实运行事件”的边界 [R04, R07]。

本文采用“方法 + 工程适配”的综述策略：先梳理可迁移到钢铁园区源网荷储场景的主流方法，再给出当前项目的推荐落地路线。综述覆盖 25 篇以上可核验来源，优先使用官方数据集页面、peer-reviewed 论文、会议论文、arXiv 预印本和官方技术文档。

## 2. 数据特性与质量问题

### 2.1 多源异构性

源网荷储数据的第一个难点是频率和时标不一致。钢铁负荷常见 15 min 或更高频采样；可再生出力和气象数据可能是 5 min、10 min、15 min、hourly 或不规则事件记录；调度、价格和预测数据又可能按市场产品或报告窗口发布。`alignment_profiles.yaml` 已把钢铁负荷配置为 `15min`，把源侧天气配置为 `1h`，并区分能量求和、功率均值、风向 circular mean、降水求和等聚合策略。这一设计与时间序列对齐文献的基本原则一致：必须先定义目标时间网格、时区、变量语义和聚合算子，再讨论插补或异常检测 [R22, R23, R24, R25]。

### 2.2 缺失机制

缺失值不只有随机点缺失。BRITS、SAITS、CSDI、GRIN 等插补方法都默认缺失模式会影响模型学习和评价，因此需要显式构造 missing mask，并区分观测值、缺失值和用于评估的人工遮盖值 [R14, R15, R16, R19]。钢铁园区至少应区分五类缺失：孤立点缺失、短块缺失、长块缺失、通道级缺失、结构性缺失。当前 `missingness_profiles.yaml` 已覆盖 point、block、periodic dropout、channel、spatial block、station dropout 和 masked reconstruction，能够支持从简单 baseline 到图时空插补的分层实验。

### 2.3 离群与真实事件

时间序列异常检测综述强调，异常检测算法常在 benchmark 上报告点级指标，但工业场景更关心事件级解释和告警可用性 [R05, R06]。在钢铁园区中，尖峰、跌落、冻结值、漂移、缩放错误和时间戳偏移可能是计量或通信错误；但停产、负荷转移、储能调峰、限电响应和风光骤降可能是合法运行事件。当前 `anomaly_profiles.yaml` 中的 spike、drop、stuck_at_constant、drift、scaling_error、timestamp_shift、wind_power_spike、pv_forecast_residual_spike 等 profile 更适合作为“注入型 benchmark 标签”，不应直接等同于真实场景下的异常语义。

## 3. 离群值检测方法

### 3.1 物理约束与规则层

钢铁园区数据质量的第一层应是物理约束，而不是黑箱模型。负荷和发电功率的非负性、额定容量上限、功率因数边界、储能 SOC 边界、最大爬坡率、能量守恒和并网点平衡关系都能产生低成本、高可解释性的 hard flags。UCI 钢铁数据中的功率因数、滞后/超前无功和负荷类型变量说明，钢铁负荷不仅有有功功率，还存在电能质量和工况类别维度 [R01]。如果后续接入真实园区数据，建议先补齐设备容量、采样频率、计量点拓扑和工况标签，再启用强物理边界。

工程建议：

- 对非负变量先做 `value < 0`、`value > capacity`、`power_factor` 越界、SOC 越界和单位缩放错误检测。
- 对能量变量按目标频率求和，对功率变量按目标频率均值或时长加权均值；不要混用能量和功率阈值。
- 对储能和并网点优先做能量平衡 residual，而不是直接用单变量分位数。

### 3.2 稳健统计与分解残差

稳健统计方法适合作为 baseline。LOF 从局部密度角度识别相对邻域稀疏点，适合多变量静态特征或滑动窗口特征 [R08]；Isolation Forest 通过随机切分隔离异常，适合高维、非线性但解释性较弱的批处理筛查 [R09]。对具有日周期和周周期的负荷数据，应先做季节趋势分解或引入 hour-of-day、day-of-week、load_type 等上下文变量，再对残差做 MAD、IQR、ESD、LOF 或 Isolation Forest。否则，换班和周末低负荷会被误判为异常。

工程建议：

- 对 `steel_15min` 负荷，先按 `load_type`、工作日/周末、小时段分组做稳健分位数或 residual 检测。
- 对 `source_weather_hourly`，风速、辐照度和发电功率应联动检测，避免把天气驱动的真实 ramp 误判为坏点。
- 对 `stuck_at_constant`，应结合持续时间、变量类型和设备状态；短时间平台期可能是储能限功率或负荷平稳运行。

### 3.3 深度异常检测

深度模型适合多变量依赖强、模式复杂、人工规则不足的阶段。VAE 类模型可通过重构误差或似然刻画异常，Donut 在季节性 KPI 数据中用 VAE 处理异常检测和缺失点 [R10]；OmniAnomaly 使用随机循环神经网络建模多变量时序分布，适合存在复杂动态依赖的工业传感器场景 [R11]；GDN 用图结构学习变量间依赖，适合源网荷储中“变量之间应互相约束”的场景 [R13]；Anomaly Transformer 用 association discrepancy 捕捉异常点与正常模式在注意力关联上的差异 [R12]；TranAD 用 Transformer 和对抗式训练增强多变量异常检测 [R26]。这些模型的共同风险是：如果训练数据中混入大量未标注真实事件，模型会把事件学成正常，或把少见但合法的生产状态标成异常。

工程建议：

- 第一阶段不直接训练深度异常模型；先建立规则 + 稳健统计 + 可解释 residual baseline。
- 当有足够长的多变量数据和事件标签后，再比较 Autoencoder/VAE、Transformer、GNN。
- 深度模型评价不能只看 point-level F1；还要看事件召回、误报时长、下游重构误差、负荷预测误差和优化结果偏差。

## 4. 缺失值重构方法

### 4.1 简单插值与模型 baseline

线性插值、前向填充、季节性均值、同类日拷贝、Kalman smoothing 和回归模型仍然是必要 baseline。它们不一定最优，但有可解释、稳定、易复现实验的优点。Copy-Paste Imputation for Energy Time Series 说明，能源时序有强日周期和周周期，直接复制相似历史片段在某些负荷/能耗数据上可成为强 baseline [R21]。矩阵补全和 Soft-Impute 则适合把“实体 x 时间”或“变量 x 时间”矩阵视为低秩结构，在跨设备或跨用户数据中恢复缺失值 [R20]。

工程建议：

- 对孤立点缺失：线性插值、样条或短窗口 Kalman 可作为第一层。
- 对短块缺失：同类日/同类工况 copy-paste、季节性均值和局部回归是稳健 baseline。
- 对长块缺失：不要仅靠插值；应标记为低置信度，并优先引入相邻计量点、生产计划、气象和负荷类型。
- 对通道级缺失：使用多变量模型或图模型，而不是单通道插值。

### 4.2 深度时序插补

BRITS 将缺失值作为 RNN 隐状态学习的一部分，并显式利用双向时间依赖 [R14]；SAITS 使用 self-attention 建模长程依赖，适合长序列和多变量缺失模式 [R15]；CSDI 使用条件 score-based diffusion 给出概率插补分布，适合需要不确定性估计的场景 [R16]；DeepMVI 把局部卷积核和低秩因子分解结合起来，适合多维时间序列的块缺失和多变量重构 [R17]；GAIN 用生成对抗网络处理一般缺失数据，但时间依赖需要额外建模 [R18]；GRIN 用图循环网络做时空插补，适合风机、光伏阵列、站点或多计量点之间存在空间/拓扑依赖的源网荷储数据 [R19]。

工程建议：

- `masked_reconstruction_random` 可用于比较 BRITS、SAITS、CSDI、DeepMVI 等模型在点缺失上的表现。
- `masked_reconstruction_block` 和 `block_missing_medium` 更接近通信中断和数据访问缺口，应作为模型选择主场景。
- `spatial_block_missing` 和 `weather_station_dropout` 更适合测试 GRIN 或其他图时空模型。
- 插补输出应保存 uncertainty 或 confidence；对优化模型而言，缺失重构点和真实观测点不应同权使用。

### 4.3 重构评价

缺失值重构不能只用 RMSE。钢铁园区应同时报告 MAE/RMSE/MAPE/sMAPE、峰值误差、能量累计误差、爬坡误差、异常事件保真度、功率因数一致性和下游任务影响。CSDI 等概率插补方法还应报告分位数覆盖率或 CRPS 类不确定性指标 [R16]。如果目标是能源系统优化，应额外检查重构数据是否改变峰谷差、储能调度、需量电费、碳排放和可再生消纳结论。

## 5. 时间序列对齐方法

### 5.1 标准化时标与重采样

对齐的基础是统一 timestamp 语义。时区缺失、夏令时、采样右闭/左闭、开始时间偏移和重复时间戳都会影响后续插补与异常检测。pandas 的 `resample` 文档说明，时间序列重采样需要显式选择频率和聚合函数 [R25]；`merge_asof` 适合把不完全同步的观测按最近时间、前向或后向规则连接，并可设置 tolerance [R24]。当前 `alignment_profiles.yaml` 已体现这些原则，但后续应把 tolerance、闭区间方向和数据延迟策略也写入 profile。

工程建议：

- 对 `steel_15min`：保留本地时区并记录时区来源，避免把生产班次语义误转为 UTC 后丢失。
- 对 `source_weather_hourly`：统一 UTC，气象和可再生源侧更适合跨地域比较。
- 对能量变量使用 sum，对功率变量使用 mean 或 time-weighted mean，对风向使用 circular mean。
- 对齐时保留 `dataset_id`、`entity_id`、`variable`、`source_file` 和 `quality_flag`，避免 join 后丢失来源。

### 5.2 异步、多分辨率与动态对齐

当数据存在延迟或不同响应时间时，固定时间戳 join 不够。DTW 能在时间轴局部伸缩条件下度量序列相似性，是经典时间序列对齐方法 [R23]；Soft-DTW 提供可微的对齐损失，可嵌入机器学习模型 [R22]。但 DTW 不适合直接作为生产数据清洗的默认步骤，因为它可能掩盖真实时延、设备故障或调度响应。对钢铁园区，更稳妥的做法是先用物理机理定义合理 lead-lag 窗口，例如气象到光伏出力近实时、价格信号到负荷响应可能有 15 min 至数小时延迟，生产计划到负荷变化可能有班次级延迟。

工程建议：

- 标准数据集构建阶段使用固定网格 + tolerance join。
- 分析“价格/天气/生产计划对负荷的滞后影响”时再引入 cross-correlation、DTW 或 learned alignment。
- 任何动态对齐结果都应保留原始 timestamp，不应覆盖原始记录。

## 6. 钢铁园区适配框架

建议把钢铁园区源网荷储数据处理拆成五层流水线：

1. **Schema 与 provenance 层**：统一 `dataset_id/entity_id/variable/unit/timestamp/source_file`，记录采样频率、时区、计量点拓扑和数据权限。
2. **物理规则层**：非负性、容量上限、SOC、功率因数、能量平衡、单位缩放、重复时间戳和不规则间隔。
3. **统计 baseline 层**：按工况、负荷类型、工作日、小时段和季节分组的 robust z-score、IQR、MAD、分解残差、LOF、Isolation Forest。
4. **重构与对齐层**：按缺失机制选择插值、copy-paste、矩阵补全、BRITS/SAITS/CSDI/DeepMVI/GRIN，并用固定网格、as-of join 和必要的 lead-lag 分析完成多源对齐。
5. **高级模型与下游验证层**：在事件标签和足够数据规模具备后使用 VAE/Transformer/GNN 异常检测，并用预测、调度、优化和碳排结果验证数据处理是否改变结论。

该框架的核心原则是“先标记，再决定是否修复”。对钢铁负荷而言，异常标签至少应区分 `data_error`、`communication_failure`、`meter_fault`、`process_event`、`demand_response`、`renewable_weather_event` 和 `injected_benchmark_anomaly`。如果没有这类标签，深度异常检测模型的输出只能作为候选告警，不能作为删除或覆盖数据的依据。

## 7. 方法选型建议

### 7.1 当前项目优先级

| 优先级 | 方法 | 适用 profile | 目的 | 备注 |
|---|---|---|---|---|
| P0 | timestamp validation、duplicate/non-monotonic check、固定频率 resample | `steel_15min`, `source_weather_hourly` | 构建可信时间网格 | 必须先于异常检测和插补 |
| P0 | 物理边界与单位检查 | `scaling_error`, `timestamp_shift` | 捕捉明显坏点 | 需要补充容量、单位、SOC、拓扑元数据 |
| P1 | robust quantile/MAD/IQR + 分组上下文 | `spike`, `drop` | 可解释 baseline | 分组变量包括 `load_type`、小时、工作日 |
| P1 | constant-run 与 frozen-meter 检测 | `stuck_at_constant` | 检测通信/仪表冻结 | 要排除合法稳定运行 |
| P1 | 线性/季节性/copy-paste 插补 | `point_missing_light`, `block_missing_medium` | 重构 baseline | 能源时序 copy-paste 是强基线 [R21] |
| P2 | Soft-Impute/矩阵补全 | `sensor_channel_missing` | 多实体或多变量低秩恢复 | 适合多个计量点或多风机/光伏阵列 [R20] |
| P2 | BRITS/SAITS/CSDI/DeepMVI | `masked_reconstruction_random`, `masked_reconstruction_block` | 深度插补比较 | CSDI 可提供不确定性 [R14-R17] |
| P2 | GRIN/图时空插补 | `spatial_block_missing`, `weather_station_dropout` | 空间/拓扑缺失重构 | 需要实体图或地理邻接 [R19] |
| P3 | VAE/Transformer/GNN 异常检测 | `drift`, `pv_forecast_residual_spike`, 多变量 residual | 高级异常筛查 | 需事件标签和长历史 [R10-R13, R26] |

### 7.2 不建议作为第一阶段默认项

- 不建议直接用深度模型替代规则层。深度模型需要训练数据分布稳定，且难解释误报原因 [R06]。
- 不建议把插补后的数据覆盖原始数据。应保留 original、cleaned、imputed、mask 和 confidence。
- 不建议用单一全局阈值处理钢铁负荷。负荷类型、班次、检修和生产节奏会改变正常范围 [R01-R03]。
- 不建议在没有 tolerance 和时区策略的情况下 join 多源数据。时间对齐错误会被后续模型误学为异常或滞后关系 [R24, R25]。

## 8. 研究空白

1. **钢铁园区公开源网荷储数据稀缺**：现有钢铁公开数据主要是用电预测数据，缺少源侧、储能、并网点、生产计划和设备拓扑的联动数据 [R01-R03]。
2. **真实事件标签不足**：异常检测文献多使用通用 benchmark 或人工注入异常，难区分钢铁生产事件和计量错误 [R05, R06]。
3. **数据处理与下游优化脱节**：多数插补研究报告 RMSE/MAE，但较少报告重构误差对储能调度、峰值需量、碳排和可再生消纳的影响 [R14-R21]。
4. **时间对齐策略缺少工程审计**：DTW、Soft-DTW 和 learned alignment 能提高相似性，但在能源系统中可能掩盖真实滞后、数据延迟或控制响应 [R22, R23]。
5. **不确定性传递不足**：概率插补和异常分数应进入后续优化或预测的不确定性分析，而不是只生成单点清洗结果 [R16]。

## 9. 证据矩阵

| ID | 来源 | 场景 | 方法类别 | 数据类型 | 优点 | 局限 | 钢铁园区适配 |
|---|---|---|---|---|---|---|---|
| R01 | UCI Steel Industry Energy Consumption | 钢铁用电 | 官方数据集 | 15 min 钢铁负荷 | 直接钢铁场景 | 不含完整源网储 | 高 |
| R02 | Sathishkumar et al. | 钢铁用电预测 | ML 预测 | 钢铁建筑/工厂用电 | 说明负荷可建模 | 偏预测非数据质量 | 中 |
| R03 | Al-shaibani et al. | 钢铁用电预测 | 树模型/ML | UCI 钢铁数据 | 可作预测下游验证 | 不解决异常语义 | 中 |
| R04 | Chandola et al. | 通用异常检测 | 综述 | 多领域 | 定义异常类型 | 非能源特化 | 中 |
| R05 | Blazquez-Garcia et al. | 时间序列异常 | 综述 | 时间序列 | 区分点/上下文/子序列 | 不给工业规则 | 高 |
| R06 | Darban et al. | 深度 TSAD | 综述 | 时间序列 | 覆盖深度模型与评价 | benchmark 偏通用 | 中 |
| R07 | Ho & Armanfard | 图异常检测 | 综述 | 图/多变量 | 适合变量依赖 | 非能源特化 | 中 |
| R08 | Breunig et al. | 局部离群 | LOF | 表格/窗口特征 | 可解释局部密度 | 对尺度敏感 | 中 |
| R09 | Liu et al. | 通用离群 | Isolation Forest | 高维特征 | 快速强 baseline | 时间结构弱 | 高 |
| R10 | Xu et al. Donut | KPI 异常 | VAE | 季节 KPI | 能处理缺失与季节性 | 业务语义弱 | 中 |
| R11 | Su et al. OmniAnomaly | 多变量异常 | 随机 RNN | 传感器时序 | 建模动态依赖 | 解释和训练成本高 | 中 |
| R12 | Xu et al. Anomaly Transformer | 多变量异常 | Transformer | 多变量时序 | 捕捉关联差异 | 需长历史 | 中 |
| R13 | Deng & Hooi GDN | 多变量异常 | GNN | 多变量传感器 | 学变量图依赖 | 需合理变量图/训练 | 高 |
| R14 | Cao et al. BRITS | 缺失重构 | 双向 RNN | 多变量时序 | 显式学习缺失 | 长序列成本高 | 高 |
| R15 | Du et al. SAITS | 缺失重构 | Self-attention | 多变量时序 | 长程依赖强 | 数据量需求较高 | 高 |
| R16 | Tashiro et al. CSDI | 缺失重构 | Diffusion | 多变量时序 | 概率插补 | 训练成本高 | 高 |
| R17 | Bansal et al. DeepMVI | 缺失重构 | CNN + 低秩 | 多维时序 | 适合块缺失 | 工程复杂度中高 | 高 |
| R18 | Yoon et al. GAIN | 缺失重构 | GAN | 表格/一般缺失 | 经典生成式插补 | 时间依赖需扩展 | 中 |
| R19 | Cini et al. GRIN | 时空缺失 | 图循环网络 | 站点/传感器时序 | 适合空间块缺失 | 需图结构 | 高 |
| R20 | Mazumder et al. Soft-Impute | 矩阵补全 | 低秩矩阵 | 实体 x 时间 | 简洁可复现 | 非线性弱 | 中 |
| R21 | Weber et al. Copy-Paste | 能源插补 | 周期片段拷贝 | 能源时序 | 强 baseline、易解释 | 长期漂移弱 | 高 |
| R22 | Cuturi & Blondel | 时间对齐 | Soft-DTW | 时间序列 | 可微对齐 | 可能掩盖真实延迟 | 中 |
| R23 | Sakoe & Chiba | 时间对齐 | DTW | 序列 | 经典动态对齐 | 不适合默认清洗覆盖 | 中 |
| R24 | pandas `merge_asof` | 工程对齐 | as-of join | 异步时序 | 实用 tolerance join | 非学术方法 | 高 |
| R25 | pandas `resample` | 工程对齐 | 重采样 | 规则时序 | 直接映射当前 profile | 需正确聚合语义 | 高 |
| R26 | Tuli et al. TranAD | 多变量异常 | Transformer | 多变量时序 | 联合重构与检测 | 需谨慎调参 | 中 |
| R27 | Meyer wind SCADA | 可再生运维 | 正常行为模型 | 风机 SCADA | 源侧异常参考 | 风电非钢铁 | 中 |

## 10. 参考文献

R01. UCI Machine Learning Repository. (2023). [Steel Industry Energy Consumption](https://archive.ics.uci.edu/dataset/851/steel%2Bindustry%2Benergy%2Bconsumption). DOI: 10.24432/C52G8C.

R02. Sathishkumar, V. E., Shin, C., & Cho, Y. (2021). Efficient energy consumption prediction model for a data analytic-enabled industry building in a smart city. *Building Research & Information*. DOI: 10.1080/09613218.2020.1809983.

R03. Al-shaibani, S. H. S., et al. (2023). [Power consumption prediction for the steel industry](https://arxiv.org/abs/2307.07597). arXiv:2307.07597.

R04. Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey. *ACM Computing Surveys*, 41(3), 1-58. DOI: 10.1145/1541880.1541882.

R05. Blazquez-Garcia, A., Conde, A., Mori, U., & Lozano, J. A. (2021). A review on outlier/anomaly detection in time series data. *ACM Computing Surveys*, 54(3), 1-33. DOI: 10.1145/3444690.

R06. Darban, Z. Z., Webb, G. I., Pan, S., Aggarwal, C. C., & Salehi, M. (2024). [Deep Learning for Time Series Anomaly Detection: A Survey](https://arxiv.org/abs/2211.05244). arXiv:2211.05244.

R07. Ho, T. K. K., & Armanfard, N. (2023). [Graph-Based Time-Series Anomaly Detection: A Survey](https://arxiv.org/abs/2302.00058). arXiv:2302.00058.

R08. Breunig, M. M., Kriegel, H. P., Ng, R. T., & Sander, J. (2000). LOF: Identifying density-based local outliers. *ACM SIGMOD*. DOI: 10.1145/342009.335388.

R09. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. *IEEE ICDM*. DOI: 10.1109/ICDM.2008.17.

R10. Xu, H., Chen, W., Zhao, N., et al. (2018). [Unsupervised Anomaly Detection via Variational Auto-Encoder for Seasonal KPIs in Web Applications](https://arxiv.org/abs/1802.03903). arXiv:1802.03903.

R11. Su, Y., Zhao, Y., Niu, C., et al. (2019). Robust anomaly detection for multivariate time series through stochastic recurrent neural network. *KDD*. DOI: 10.1145/3292500.3330672.

R12. Xu, J., Wu, H., Wang, J., & Long, M. (2021). [Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy](https://arxiv.org/abs/2110.02642). arXiv:2110.02642.

R13. Deng, A., & Hooi, B. (2021). [Graph Neural Network-Based Anomaly Detection in Multivariate Time Series](https://arxiv.org/abs/2106.06947). arXiv:2106.06947.

R14. Cao, W., Wang, D., Li, J., Zhou, H., Li, L., & Li, Y. (2018). [BRITS: Bidirectional Recurrent Imputation for Time Series](https://arxiv.org/abs/1805.10572). arXiv:1805.10572.

R15. Du, W., Cote, D., & Liu, Y. (2023). [SAITS: Self-Attention-based Imputation for Time Series](https://arxiv.org/abs/2202.08516). *Expert Systems with Applications*, 219, 119619.

R16. Tashiro, Y., Song, J., Song, Y., & Ermon, S. (2021). [CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation](https://arxiv.org/abs/2107.03502). arXiv:2107.03502.

R17. Bansal, P., Deshpande, P., & Sarawagi, S. (2021). [DeepMVI: Deep Learning for Missing Value Imputation in Multidimensional Time Series](https://arxiv.org/abs/2103.01600). arXiv:2103.01600.

R18. Yoon, J., Jordon, J., & van der Schaar, M. (2018). [GAIN: Missing Data Imputation using Generative Adversarial Nets](https://arxiv.org/abs/1806.02920). arXiv:1806.02920.

R19. Cini, A., Marisca, I., & Alippi, C. (2022). [Filling the Gaps: Multivariate Time Series Imputation by Graph Neural Networks](https://arxiv.org/abs/2108.00298). arXiv:2108.00298.

R20. Mazumder, R., Hastie, T., & Tibshirani, R. (2010). [Spectral Regularization Algorithms for Learning Large Incomplete Matrices](https://jmlr.org/papers/v11/mazumder10a.html). *JMLR*, 11, 2287-2322.

R21. Weber, J., et al. (2021). [Copy-Paste Imputation for Energy Time Series](https://arxiv.org/abs/2101.01423). arXiv:2101.01423.

R22. Cuturi, M., & Blondel, M. (2017). [Soft-DTW: a Differentiable Loss Function for Time-Series](https://arxiv.org/abs/1703.01541). arXiv:1703.01541.

R23. Sakoe, H., & Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 26(1), 43-49. DOI: 10.1109/TASSP.1978.1163055.

R24. pandas Development Team. (2026). [`pandas.merge_asof`](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html) documentation.

R25. pandas Development Team. (2026). [`DataFrame.resample`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html) documentation.

R26. Tuli, S., Casale, G., & Jennings, N. R. (2022). [TranAD: Deep Transformer Networks for Anomaly Detection in Multivariate Time Series Data](https://arxiv.org/abs/2201.07284). arXiv:2201.07284.

R27. Meyer, A. (2020). [Multi-target normal behaviour models for wind farm condition monitoring](https://arxiv.org/abs/2012.03074). arXiv:2012.03074.

## 11. AI 辅助说明

本文使用 AI 辅助检索、归纳和草拟。所有进入参考文献的核心来源均按题名、DOI、arXiv 或官方页面做了可核验链接记录；仍建议在正式论文投稿前使用 Web of Science、Scopus、IEEE Xplore、ACM Digital Library 或出版社页面再次导出标准 BibTeX。
