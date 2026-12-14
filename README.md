# 数据中心网络中的大模型通信优化与 SimAI 复验

**本项目旨在完成可复现的硕士毕业设计研究闭环。** 从论文机制出发，构造可审计的工作负载，在 [SimAI](https://github.com/aliyun/SimAI/tree/cef83f9ddd96540e3e9f48934f11335d52d54fce) 中做包级仿真，组合算法、拆解收益，再用新布局、负载、规模和强对照验证。结论限于通信阶段。

## [三条论文方向 · 理论、实验与可编辑章节稿](docs/manuscripts.md)

**优先推荐 KV 调度。** 如果更偏向集合通信，AllReduce 可独立成文，适用条件是一次调用期间已知且固定的异构上联。MoE 的主要成果是固定副本条件下的任务峰值约束和同步信息压缩。三份中文 Word 稿分别给出了问题、算法、推导、图表和反例。

| 可编辑稿 | 本轮主要证据 | 写作时需保留的限制 |
|---|---|---|
| [KV 传输调度](reports/manuscripts/kv.docx) | [256 端点、动态缓存](docs/ready_kv.md)下，联合选端选路并计入对已有传输的影响，对话和工具请求平均用时分别降低 7.71% 和 4.05% | 传输量缩放到 1/512，主组未计控制耗时。[串行排队与并行控制](docs/ready_kv_parallel.md)可改变算法排序 |
| [递归 AllReduce](reports/manuscripts/ar.docx) | [128 端点新布局](docs/ready_ar.md)下，16/32 架降速时择序缩短 17.01%，32/32 架降速时分片换位另有 6.36% 的独立收益 | 两组收益不能相加，24/32 架降速时换位反而慢 1.41% |
| [MoE 固定副本分流](reports/manuscripts/moe.docx) | [部分计数](docs/ready_moe.md)使单条控制消息净荷下降 43.75%，并给出任务峰值界和最优性证书 | [Qwen3 公开路由衍生负载](docs/expert_trace.md)原编号布局下整轮通信快 2.45%，未达到预设的 3% |

执行 `python3 -m tools.check_manuscripts` 可离线核对本轮 **1,663 条网络记录**和章节稿结构，记录含标定和控制对照。阅读[论文与机制对照](docs/ready_related.md)、[理论与验证](docs/proofs.md)及[实验数据清单](evidence/SHA256SUMS)可定位各项结论的依据。

## [前一轮 · 四个候选方向的追加验证](docs/next_round.md)

该轮增加 **2,530 条 SimAI 仿真记录**。当时优先考虑[分离推理 KV 调度](docs/thesis_kv.md)作为毕业设计主线。[固定专家副本下的 MoE 分流](docs/moe_fixed.md)和[同步成本](docs/moe_counts.md)初验中，稳定热点组改善 7.31%，额外付费时可能超出均匀流量的预算。原第二选择作业放置在普通负载下未通过复验。执行 `python3 -m tools.check_followup` 可用提交的摘要复核四组试验。

| 研究问题 | 新增证据 |
|---|---|
| A · AllReduce | [竞争流数、过期观测、混合负载，以及 512 端点下的奇偶排序对照](docs/collective_next.md) |
| C · 训推共网 | [分片借用与大请求反例](docs/shared_next.md) · [训练时间不确定性](docs/gap_prediction.md) · [片数限制和 40 轮训练](docs/shared_cap.md) |
| D · 作业放置 | [普通混合负载、碎片化与常驻作业损害](docs/placement_next.md) |
| E · MoE | [副本容量和计算峰值](docs/moe_next.md) · [同副本分流](docs/moe_fixed.md) · [AllGather 开销](docs/moe_counts.md) |

## [首轮筛选 · 五个方向的实验结论与排序](docs/five.md)

上一轮形成了 **[KV 传输的选端与路径联合调度](docs/thesis_kv.md)** 和 **[环形作业的增量放置与路径分配](docs/thesis_place.md)** 两份论文大纲，列出关联贡献、逐章实验、强对照和失效条件。该轮包含 3,804 条策略记录，另有 288 次在线缓存独立重放和 36 次单路径仿真。使用 `python3 -m tools.check_five` 离线核对，见[背景和文献](docs/five_background.md)与[双机可选验证](docs/endpoints.md)。

| 分支 | 新一轮实验 |
|---|---|
| A | [用业务竞争代替物理降速，检查 AllReduce 换位何时失效](docs/pressure.md) |
| B | [从相同缓存命中到完成事件驱动的在线 KV 调度](docs/live.md) |
| C | [训推共网下数据路径和反向 ACK 的隔离](docs/protect.md) |
| D | [固定常驻作业时的机架选择](docs/place.md)与[C++ 调度核心](docs/place_fast.md) |
| E | [MoE 传输次数受限时的分片和错峰](docs/moebudget.md) |

## 前期研究 · 异构上联下的 AllReduce

[固定降速条件下的两项贡献](docs/conclusions.md)汇总同一批布局上原序、近邻、统一择序和组合方案的绝对耗时。对一般共享网络的适用性以[新对照](docs/pressure.md)为准。

[22 页图文报告（PDF）](reports/layout.pdf) · [可在线阅读的 Markdown](reports/layout.md) · [128 端点逐轮交互页](reports/layout.html) · [固定复验规则](docs/layout_protocol.md)

报告以两项相关机制为主线。第 3–5 页给出归约语义、机架配对和换位方法，第 6–16 页用强对照、反例和规模实验检验收益与成本，第 17–18 页检查取消全局同步后能否保留收益，第 19–20 页独立复现论文作者的仿真，第 21–22 页列出适用边界与复核入口。

固定同一个递归折半与倍增算法，让在不同脊方向上降速的机架尽可能避开早期的大消息交换。四个独立分片可以使用不同的机架顺序，分散无法避开的冲突。两端机架的慢上联方向不同时，共同可用的健康路径从三条减至两条。研究面向启动前已知的链路速率，暂不计故障定位、分发计划及计算代价。

逐轮交互页含正反案例和原始时间，下载后可直接用浏览器打开。[事先固定的比较规则](docs/layout_protocol.md)及[已有工作与适配边界](docs/hetero_prior.md)给出测量方法。每端点 4 MiB，在 32 个机架中分别随机选 4、16、24、32 个，使每个受影响机架的一条 100 Gbit/s 上联降至 25 Gbit/s。每档 12 个配对种子。下列比较都将消息在两端同时健康的路径间等分。

- 半数机架降速时，统一选序比原序缩短 16.88%，比近邻重排适配版缩短 14.91%，比从八组分片随机排列中择优缩短 11.89%。
- 所有机架降速时，逐分片换位在统一选序基础上再缩短 5.48%，11 胜 1 平。24 个机架降速时平均延长 0.09%，其中 11 平 1 负。不同档位的百分比不能相加。
- 只影响 4 个机架时，组合策略与从八个统一随机排列中择优基本持平。公开的 [624 条策略记录](results/diversity/portfolio_confirm.csv)含 503 组不同输入。相同输入不重复计为独立样本。

安装 Python 依赖后，在项目根目录执行 `python3 -m tools.check_allreduce`，可离线核对各组配对结果。构建 SimAI 后，用 `python3 -m tools.check_allreduce --sample 8302` 在临时目录重跑一个布局种子，核对 8 条策略记录对应的 7 个不同输入及 27,824 条 QP 完成记录。按步骤生成双叶标定和独立验证的原始轨迹后可执行 `python3 -m src.layout_audit --suites confirm --raw`，再用 `python3 -m src.layout_view` 重建逐轮页面。

**更严格的同类对照**　[四组消融](docs/layout_controls.md)发现无约束随机排列的八个估值经常全平。另取 16 个全体降速布局，在同一类别内洗牌分片。等距换位比[同类随机八次择优](docs/shards_control.md)平均缩短 1.54%，16 个布局均胜出。固定类别和首分片时，等距换位有 15 个布局达到[整数下界](docs/layout_oracle.md)。该下界只覆盖所用上联模型。[分片置换与已有工作的区别](docs/layout_related.md)另列最接近的先例和仍未覆盖的条件。

[更简单的换位规则](docs/layout_swap.md)也有效。128 端点下，采用同类内步长 1 的循环换位，实测比统一择序快 5.60%，与等距换位各胜 8 次。这一组没有分出两种规则的优劣。

**规模与适用边界**　[首轮及开发组审计](results/diversity/portfolio_audit.csv)核对 1,955 条策略记录，含 720 条双叶标定。以下均在快路径等分、4 MiB、慢上联 25 Gbit/s 下比较。降幅按布局配对，未将四档条件混在一起估计。详见[完整配对表](results/diversity/portfolio_pairs.csv)。

| 端点 / 机架 | 每档布局数 | 半数降速，统一择序对原序 | 半数降速，统一择序对近邻 | 全部降速，换位对统一择序 |
|---|---:|---:|---:|---:|
| 128 / 32 | 12 | 16.88% | 14.91% | 5.48% |
| 256 / 64 | 4 | 17.34% | 16.53% | 7.69% |
| 512 / 128 | 4 | 17.40% | 14.51% | 7.15% |

**[每架 8 个端点的补充实验](docs/shards_scale.md)**　将独立分片数从 4 增至 8，每架仍有 4 条上联。下表最后一列的对照也允许在同一降速类别内换位。各组[输入及验收条件](docs/shards_protocol.md)在运行前固定。[原始记录摘要](results/diversity/shards_receipts.csv)和[配对降幅](results/diversity/shards_contrasts.csv)可逐项核对。

| 端点 / 机架 | 每档布局数 | 半数降速，择序对近邻 | 全部降速，换位对择序 | 全部降速，换位对同类随机八次择优 |
|---|---:|---:|---:|---:|
| [256 / 32](results/diversity/shards_width.csv) | 8 | 13.27% | 9.01% | 1.60% |
| [1,024 / 128，首批](results/diversity/shards_large.csv) | 4 | 15.43% | 9.74% | 1.90% |
| [1,024 / 128，独立复验](results/diversity/shards_holdout_effects.csv) | 12 | 14.96% | 10.88% | 1.64% |

在[独立复验](docs/shards_holdout.md)的全部降速组，等距换位相对步长 1 缩短 **1.74%**，12 胜，QP 传输次数相同。相对原序缩短 **11.72%**，QP 传输次数增加 15.42%。[84 个输入](results/diversity/shards_holdout.csv)逐条核对了 3,810,432 条 QP。等距换位相对步长 1 的每次平均节省为 11.45 微秒，其中 7.45 微秒来自 128 KiB 与 64 KiB 两档的折半和反向收集。[逐轮数据](results/diversity/shards_holdout_rounds.csv)保留了所有布局。这组只测试全局轮同步，不把 128 和 1,024 端点间的变化单独归因于分片数。

规划计时使用首批 4 个布局。所有机架均降速时，换位比统一择序每次平均省约 70 微秒。本机同时运行其他实验时，[Python 线程 CPU 计时](results/diversity/shards_cost.csv)的两组规划中位数相差 16.72 毫秒。若规划完全串行、同一计划可重复使用且每次节省不变，汇总估算需使用 239 次才能摊回这部分额外计算。按四个布局各自计算，分别为 225、538、140、212 次。链路检测和计划下发另计。

[C++ 规划器复验](docs/layout_planner.md)将上述判断化简为检查各分片是否仍把最高负荷集中在同一个端口。对 208 条既有策略记录，重建的 QP 输入摘要全部相同。1,024 端点、全体降速时，相对同一 C++ 统一择序实现，两次测得增加换位的额外 CPU 时间中位数为 1.21 和 2.23 微秒，均低于四个布局各自的单次通信节省。此处未测真实控制器时延。

**只等通信双方就绪时**　[同步范围复验](docs/pair_results.md)保持机架排列和传输输入不变，取消每轮的全网等待。128 端点半数降速时，统一择序比近邻重排缩短 13.29%，全体降速时换位比统一择序缩短 5.84%。与同类随机八次择优相比，16 个补充布局中 13 胜 3 负，平均降幅为 0.90%。1,024 端点下，三种比较分别为 13.88%、9.03%、2.55%。[280 条记录](results/diversity/pair.csv)含 221 个不同的局部调度输入，另做 3 次全局控制。模型假定伙伴完成状态即时可见。

[边界组](results/diversity/portfolio_limits.csv)显示，不能简单停用所有降速链路。128 端点、全部机架的慢上联为 50 Gbit/s 时，在按容量比例拆分的原序上只替换映射缩短 4.13%，同时改为快路径等分则平均延长 2.18%。另用 64 KiB、1 MiB 输入，完整映射也未稳定超过比例分流的原序。

## 不同机制的独立比较

各条实验线分别选用作业时间、集合操作完成时间或传输完成时间。不同任务的百分比不能直接合并。扩展实验单列于 [results/diversity](results/diversity)，不计入下方 KV 实验的运行总数。

| 研究问题 | 结果和复现命令 |
|---|---|
| 多作业错峰和集合通信调序能否互补？ | [472 次运行](docs/stagger.md)。128 端点、256 KiB、异周期下，局部优先的同步折半加倍快于递归倍增调度。在 32 KiB 组，两者次序相反。 |
| 同步拥入时，如何协调 coflow 顺序和接收端并发？ | [834 次运行](docs/incast.md)。按前序字节错峰改善平均作业时间，部分尾延迟恶化。新排序未稳定超过同条件的 BSSI。 |
| 慢上联下能否改进分层 AllReduce？ | [分组与分片对照](docs/hetero.md)和[独立随机布局](docs/hetero_stress.md)共 462 次。等频降速方向下，128 端点、4 MiB 的排序收益达到约 14%。32 个机架中随机 4 个降速时，同一排序反而平均慢 10.72%。 |
| 扩容时，如何用较少的跨叶流量传输权重？ | [244 个独立配置](docs/fanout.md)。128 端点、32 块、2 条上联下，短链与二项式流水组合缩短 6.67%。增加到 4 条上联后延长 17.61%。 |
| MoE 分发时，源端和目的端能否共同决定慢路径配额？ | [634 条已完成记录、610 个不同输入](docs/exchange.md)。256 端点的四档场景中，配额方案比同 QP 数的按瓶颈带宽拆分缩短 5.63%–16.26%。两档热点负载下，与单路径计数方案基本持平，单消息 P95 变差。另列两次小缓冲中断。 |

## 论文作者提供的 SimAI 复现

[MCCL 作者实验](docs/mccl.md)沿用论文作者的公开分支和预生成 XML，与上述模拟器分开构建。E1–E4 共 78 次本地测量与作者参考表逐纳秒一致。E4 在 128 个模拟 GPU 上运行一个流水段，按作者公式重构的批次时间在健康状态为 18.663 秒，单条跨机上联降速时为 102.819 秒。该组只用了 NCCL 等效计划，没有训练加速对照。

在 16 个模拟 GPU 的单集合场景另做 18 次交叉对照，单条慢上联的位置发生变化、继续沿用旧优化计划时，AllGather 和 AllToAll 耗时均增至原来的约 8 倍。交换 FIFO 和 LIFO 后，12 对模拟完成时间不变。

[40 次扩展回放](docs/rails_protocol.md)测试了在两台各 8 卡的对称网络上，能否通过[重标通信角色与数据偏移](docs/rail_xml.md)让已有计划适配新的降速位置。七个位置中，AllGather 和 AllToAll 对错位计划的平均耗时降幅为 87.42% 和 87.54%，对健康网络计划的降幅为 85.92% 和 85.94%。[逐消息复核](docs/rail_fct.md)显示，重标记降低了慢出口承担的跨机流量，集合内总传输量和 QP 数不变。不能由此推断任意故障下的在线训练收益。

## 分离式推理的跨机架 KV 缓存传输

[37 页 KV 研究报告（PDF）](reports/report.pdf) · [在线阅读正文](reports/report.md) · [97 个场景的离线交互页](reports/explorer.html) · [逐组证据](results/index.csv)

当分离式推理系统迁移 KV 缓存时，调度器能否利用已有传输的剩余需求，同时减轻路径碰撞和接收端竞争？

| 环节 | 要解决的问题 | 可核对的产物 |
|---|---|---|
| 复现与定位 | 原论文趋势能复现多少？哪些差异会影响结论？ | [五条预实验线](docs/pilots.md)、[原文与实现对照](docs/literature.md) |
| 实现与归因 | 固定接收端时如何选路？放开接收端后，联合选择还有多少收益？ | [两项机制与消融](docs/model.md)、[冻结的比较规则](docs/experiment_protocol.md) |
| 反例与修正 | 强基线能否替代复杂模型？短流是否受损？ | [直接先例及对照](docs/neighbors.md)、[决策误差与混合业务](docs/diagnostics.md) |
| 独立复验 | 换种子、用原字节量、增加端点或改变请求分布后，收益能否保持？ | [公开轨迹的映射](docs/traces.md)、[逐次仿真核验](docs/receipts.md) |

KV 方向连同早期筛选共 4,394 次包级仿真，包含 8,398,038 条传输和 324.73 TB 模拟载荷。另加 24 次前缀并列对照，共 49,152 条传输。每次运行保留输入、传输量、QP 与流控摘要。重复对照不增加独立种子数。统计和核查方法见[复验指南](docs/reproduce.md)。

### KV 传输的主要发现

[ARK 原字节量复验](reports/ark.md)覆盖 7 档负载、14 次仿真和 14,000 个请求，使用同一组 1,000 个请求调整到达间隔。七档平均 FCT 均下降，但 20 QPS 的降幅只有 16.62%，低于原文图中的 28.9%。25 QPS 时，本地平均与 P95 降幅分别为 22.60% 与 23.25%。单种子只用于判断论文趋势与数值差距。

[路径释放规则补测](docs/ark-release.md)给出一个缩放反例。同一组 25 QPS 请求上，按伪代码字面解释，在任一流完成时清除预留，平均 FCT 比仅允许持有者释放缩短 3.51%。把字节量和请求间隔都缩为 1/128 后，字面清除反而慢 7.68%。原量仅一个种子。

[主实验报告](reports/primary.md)给出了 64 端点下 28 种策略、12 个配对种子的 336 次仿真结果。[离线交互图表](reports/explorer.html)下载后用浏览器打开，可切换策略、条件和平均或尾部指标。单个样本可用[重放核对命令](docs/receipts.md)复查。

在名义负载 0.65、字节量与请求间隔同除以 128 的条件下，按有向链路剩余需求选路比随机空闲预留缩短平均 FCT 16.37%，比逐链路计数缩短 2.68%。相对计数，短请求平均变慢 2.07%。允许同样四个候选接收端后，联合选择比先选端再选路缩短平均 FCT 8.40%。效果限定于对应的网络设置。

[候选端数量复验](docs/interaction.md)采用另外八个种子。候选接收端为 1、2、4、8 个时，joint+social 比 rack+social 缩短平均 FCT 0.00%、3.56%、9.64%、11.37%。单候选的 8 对实际 QP 与流控记录一致，四个档位共用种子。

[六档负载扫描](docs/load.md)共 336 次。负载从 0.80 升至 0.95 时，联合选择相对两阶段的平均降幅从 8.61% 降到 4.93%，八个配对种子均回落。1.10 过载窗口内，联合复杂评分比两阶段快 2.20%，但比联合计数慢 4.15%。是否联合选择与如何评分需分别评估。

[网络配置对照](results/effects/fabric.csv)共 270 次，覆盖拓扑、速率、包长、传播时延和拥塞控制。九组内联合相对分步的平均 FCT 降幅为 2.55% 至 9.51%。在[修正 INT 的 HPCC 组](docs/native-smoke.md)，固定端剩余量选路相对计数反而延长 2.32%，五个种子中只有一次胜出。各组只用于比较相同网络中的策略，不能判断拥塞控制协议的优劣。

[控制器等待对照](docs/diagnostics.md)共 216 次。发放、反馈和串行服务各设为 100 微秒后，控制器的名义利用率约 95.73%，排队使发包前的平均耗时达到 1,046.87 微秒。此时联合策略比同样受限的分步策略快 5.77%，但比无需等待的分步策略慢 36.84%。此处使用缩放时钟和外加服务时间。

[热点和突发实验](results/shape.csv)覆盖 504 次仿真。名义负载同为 0.65 时，固定接收端的剩余量选路相对计数，在接收端热点组只快 0.21%，95% 配对区间跨零。换成均匀选端、每批 8、32、64 条同时到达，平均降幅分别为 3.30%、7.79%、10.55%。这些突发组里，联合策略对两阶段的平均降幅分别为 8.95%、8.50%、7.94%。详见[配对结果](results/effects/shape.csv)。

[144 次独立消融](docs/factorial.md)固定四段评分的范围。四个候选端时，联合决策相对分步决策的平均降幅为 8.13%。在同样计入旧流影响时，估计剩余量使联合决策多节省 33.85 微秒。在同样估计剩余量时，计入旧流影响使联合决策多节省 76.72 微秒。两组共用相同的完整策略，节省不能相加。单候选下的 36 对控制全部一致。

[144 次补充比较](docs/neighbors.md)沿用同一批种子。固定端时，rescap 比按竞争流去重的 BWRH 适配版缩短平均 FCT 4.41%。同样允许联合选端选路时，joint+social 比 joint+BWRH 缩短 2.22%。让后者直接读取确认进度后，平均优势缩至 0.94%，P95 降幅为 −0.60%，区间跨零。

[训练与推理共网](results/mixed.csv)另用 192 次运行核对共享链路的影响。一个或两个训练作业并发时，联合方案相对相同候选集下的分阶段方案将 KV 平均 FCT 缩短 3.7%–4.5%，训练平均作业完成时间缩短 0.1%–0.6%。每组 6 个种子，训练端和推理端分开，不模拟共享 GPU 的竞争。

[规模扫描](results/effects/scale.csv)固定每架 8 个端点、4 个脊、名义负载 0.65，字节与间隔同除以 256。16、64、128、256、512、1,024 端点下，联合选择相对两阶段分别缩短平均 FCT 1.91%、9.10%、7.75%、7.26%、6.37%、6.36%。每一档的六个种子都改善。请求数随规模从 2,048 增至 8,192，各档从空网开始，差异同时受到启动与排空影响。

[2,048 端点扩展](results/effects/scale2k.csv)采用 128 个机架、每架 16 个端点、8 个脊。每次 16,384 条请求，字节量和请求间隔同除以 256。五个种子下，固定接收端的剩余需求选路相对计数缩短平均 FCT 1.58%，联合选择相对分阶段策略缩短 7.03%。该组未按原字节量运行。

[64 端点原字节量回放](docs/diagnostics.md)每次 1,000 个请求，共六个种子。联合选择使两阶段的平均 FCT 从 290.04 ms 降至 265.08 ms，缩短 8.61%，六次均改善。将同一批请求的字节与间隔缩至 1/128，平均降幅为 8.23%。一个种子的 P99 从改善 5.76% 变为恶化 3.76%。[严格配对结果](results/fidelity.csv)与上文每次 1,536 个请求的主组分开报告。

[1,024 端点原字节量回放](docs/diagnostics.md)中，联合选择使两阶段的平均 FCT 从 217.91 ms 降至 207.55 ms，缩短 4.75%。将完全相同的 3,000 个请求按 1/128 配对回放，平均降幅变为 4.34%。三个种子中，P95 与 P99 各有一个种子发生优劣翻转。

[公开请求轨迹](docs/traces.md)中，120 次原字节量、原时间尺度的窗口回放显示，对话、工具调用原时间戳组的联合选择相对两阶段分别缩短平均 FCT 0.95% 和 2.70%。打散同桶请求后，平均耗时几乎相同。另用 [120 次完整序列回放](results/timestamp.csv)将字节量除以 128、负载调到 0.65，打散后仍有竞争，两组降幅分别为 8.99% 和 8.97%。请求时间戳只用来近似 KV 可发送时刻。

[前缀复用](docs/traces.md)另做 288 次仿真。无外加排队时，单层同速的 NetKV 适配版优先选择最少字节的接收端，平局取首个。补做的 [24 次对照](results/cache_ties.csv)只在并列者中按网络评分选择，传输量不变，平均 FCT 缩短 19.95% 至 29.12%。再允许多传数据，四个条件的额外降幅为 0.17% 至 5.61%。其中工具调用 128 块组平均降幅的区间跨零，P95 延长 0.95%。实验使用两份冻结前缀窗口，字节除以 128。

[单次决策交互页](reports/decisions.html)从 192 次回放重建 96 对干预，只替换最后一次选择，之后不再注入流量。48 个固定接收端的选路时刻中有 10 次新请求更快但整体累计耗时增加，联合选择组有 3 次。时刻根据决策前的预测优势选取，不能把比例外推到随机请求。详见[配对方法](docs/step.md)。

## 离线核验主报告

安装 Python 依赖后，在研究分支的根目录执行。下面的命令只需要公开结果表和代码，无需构建 SimAI、下载请求轨迹或保留本地仿真缓存。最后一条命令会重新生成报告正文及六张图。

~~~bash
python3 -m pip install -r requirements.txt
python3 -m tools.check_allreduce
python3 -m src.layout_planner
python3 -m src.rail_fct
python3 -m src.rails
python3 -m src.mccl_tables
python3 -m pytest -q tests/test_layout_book.py tests/test_pair.py tests/test_rail_report.py tests/test_mccl_tables.py
python3 -m src.layout_book
~~~

要生成 PDF，再安装 requirements-report.txt 并运行文末的字体准备和排版命令。全套测试中含真实调用包级仿真器的集成测试，须先完成下面的编译和样例检查。

## 准备包级仿真环境

适用于 Linux、Python 3.10+、GCC 11、CMake、Ninja。模拟网络无需 GPU。将已初始化子模块的 SimAI 放在本项目的相邻目录，或通过 SIMAI_SOURCE 指定其绝对路径。

```bash
git clone https://github.com/aliyun/SimAI.git ../SimAI-clean
git -C ../SimAI-clean checkout cef83f9ddd96540e3e9f48934f11335d52d54fce
git -C ../SimAI-clean submodule update --init SimCCL ns-3-alibabacloud
python3 -m pip install -r requirements.txt
JOBS=4 ./tools/build.sh
./tools/native_smoke.sh
python3 -m pytest -q tests
```

如果已有对应 SimAI 源码，从安装 Python 包开始即可。构建只在本项目内写入 build 和 bin。原生 8 卡样例的字节核对见[验证记录](docs/native-smoke.md)。回放入口沿用 SimAI 的 sim_send、SendFlow、RDMA、交换机、QP 完成事件。研究脚本负责生成输入和读取结果。修正及内存配置见 tools/patch.py 和 tools/compat.py，使用单个顺序事件队列，跨实验并发。

## 运行

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
# 小样，约 1 分钟量级，实际用时取决于 CPU
python3 -m src.study --tag pilot_ark --seeds 71 72 73 --rates 1 5 15 25 30 --count 384 --scale 256 --workers 3 --audit
python3 -m src.pilots --workers 3
# 论文规模。每个负载与策略组合模拟约 1.7 TB，可能需要数小时
python3 -m src.study --tag paper --seeds 20261212 --rates 25 5 30 1 10 15 20 --workers 6
```

每次完成的实验在 runs 下保留输入、QP 完成日志、流表和含 SHA-256 的清单，results 中为汇总表。使用新标签可以隔离不同实验，修改代码后请在空的运行目录中重跑。论文 PDF、模拟器源码副本、编译产物和逐包日志不随版本库分发。

## 研究资料

- [KV 传输方向的论文结构与答辩证据](docs/thesis.md)
- [文献地图与备选方向](docs/literature.md)和 [59 条 BibTeX](papers/references.bib)
- [五条实验线的预实验](docs/pilots.md)、[控制器机制和消融](docs/model.md)
- [事先确定的比较规则](docs/experiment_protocol.md)、[Mooncake 请求轨迹的用法](docs/traces.md)
- [BWR 直接先例和额外强基线](docs/neighbors.md)、[独立重算与混合业务](docs/diagnostics.md)
- [评分与联合选择的交互效应](docs/interaction.md)
- [四段链路口径一致的独立复验](docs/factorial.md)
- [从汇总表重算、从输入重跑和全量复验](docs/reproduce.md)

查看 KV 研究及其预实验的计划数、汇总表已有行数和审计通过数可运行 `python3 -m src.closure --status`。对五种策略做一次全新的 SimAI 对照复跑可运行 `python3 -m src.closure --sample 3101`。复跑使用独立目录，核对实际出口、QP 记录和流完成时间。单个种子只用来核对程序，主结论使用全部配对种子。

## 复现 KV 研究

只有公开表格时，在仓库根目录运行以下命令即可验证结果清单、重算比较、重建正文与交互页。检查和生成正文都不需要下载原始轨迹或编译 SimAI。需要从头跑完整验证时，按[全量复验文档](docs/reproduce.md)使用独立目录。

~~~bash
python3 -m src.closure --check
python3 -m src.report
python3 -m src.explorer
~~~

以下命令演示怎样分组运行。先完成准备阶段的原生样例、上面的 pilots 和两条 study 命令，它们产生 baseline 要读取的原始记录。design 和 real 负责启动实验，成功后再执行相应的 evaluate。加上 --raw 会逐条核对 SimAI 的 QP 完成日志和输入。已有原始记录时默认先核对哈希，若输入或程序改变则拒绝复用。

```bash
python3 -m src.baseline pilots pilot_ark paper
python3 -m src.design discover refine --workers 4
python3 -m src.design primary --workers 8
python3 -m src.evaluate primary --raw
python3 -m src.design load shape choices timing fabric --workers 8
python3 -m src.design scale --workers 5
python3 -m src.design scale2k --workers 2
python3 -m src.design unscaled16 unscaled64 --workers 10
python3 -m tools.traces
python3 tools/build_probe.py --netkv
python3 -m src.real natural timestamp mixedcache --workers 8
python3 -m src.evaluate discover refine load shape choices timing fabric scale scale2k unscaled16 unscaled64 natural timestamp mixedcache --raw
python3 -m src.trace_audit
python3 -m src.cache_ties --run --raw --workers 2
```

只需查询实验数量时可执行 `python3 -m src.design primary scale --describe`。若要下载并提取论文，另安装 requirements-report.txt，执行 `python3 tools/papers.py`。需要联网访问原文，读取失败会记录在 papers/retrieval.tsv，不影响仿真。

[独立误差检查与训练背景流协议](docs/diagnostics.md)提供可选的进度观察器和混合业务实验。用浏览器打开 reports/explorer.html 即可切换基线、指标和条件，并下载当前条件的逐种子 CSV。选择“公开轨迹 · 最少字节并列”可比较按顺序选端、同字节量看网络和允许增加字节量三种方案。

历史归档保留[预实验阶段的选题依据](reports/proposal.pdf)和[对应 Markdown](reports/proposal.md)，用于核对方案形成过程。生成 PDF 使用 Noto Sans CJK SC。字体与授权文件经 SHA-256 校验后留在本地。

```bash
python3 -m pip install -r requirements-report.txt
python3 tools/fonts.py
python3 -m src.layout_book --pdf
python3 -m src.report --pdf
python3 -m src.review --pdf
```
