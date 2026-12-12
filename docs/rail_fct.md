# 从 MCCL 的消息完成日志核对故障位置和出口负载

在[双机 16 卡的故障置换实验](rails_protocol.md)中，移动故障后继续使用为位置 0 优化的计划，称为错位。按相同的 GPU 置换规则调整该计划，称为重标记。下表汇总位置 1–7 的每次配对，使用作者的 2 GiB 名义输入。物理出口 k 是首台服务器上连接降速链路的 GPU。接收方向的净荷也有相同变化，双向分别计算。

| 集合 | 每个 XML 块 | 慢出口跨机发送块数 | 发送净荷 | 降幅 | 50 Gbit/s 单向净荷序列化下界 |
|---|---|---|---|---|---|
| AllGather | 32 MiB | 8 → 1 | 256 → 32 MiB | 87.50% | 42.950 → 5.369 ms |
| AllToAll | 128 MiB | 9 → 1 | 1,152 → 128 MiB | 88.89% | 193.274 → 21.475 ms |

**每种集合内的总传输量和 QP 数保持不变。** 重标记改变各物理出口承载的份额。下界只计指定方向的净荷，不能代替全网计时。下表是每次执行的总量，跨机栏合计两个方向，包含转发。仅发生在 GPU 本地的拷贝不会产生网络消息。

| 集合 | 每个 XML 块的 512 KiB 流水片 | 消息完成行 | 复用的 QP | 网络总净荷 | 其中跨机 |
|---|---|---|---|---|---|
| AllGather | 64 | 61,440 | 286 | 30 GiB | 3,648 MiB |
| AllToAll | 256 | 90,112 | 275 | 44 GiB | 16,384 MiB |

## 两个时刻分别说明什么

[作者工作负载代码](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/astra-sim/workload/Workload.cc#L237-L252)仅由 rank 0 调用报告函数，打印 `all passes finished`。[网络前端](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/entry.h#L479-L494)在等待中的回调、消息和接收队列清空后打印 `All messages finished`。后一个时刻用于[三个来源组](../results/mccl)。在本次核对的 34 份 FCT 文件中，逐行计算 QP 创建时刻加该行累计耗时，再取最大值，均与全网停止时刻逐纳秒一致。

最大的差距出现在 AG、位置 4、stale。rank 0 在 5,521,020 ns 报告，全网在 43,518,039 ns 停止，间隔 37.997019 ms。期间另有 2,792 行完成确认。这些记录无法区分其中有多少消息的净荷在报告时已经到达接收端。

### 逐位置复核

每格按错位 → 重标记列出。采用 LIFO，时长从仿真时钟零点计算。最后一列统计完成确认时刻严格晚于 rank 0 报告的记录数。

| 集合 | 位置 | 全网停止（ms） | 停止与报告的间隔（ms） | 晚于报告的消息数 |
|---|---|---|---|---|
| AllGather | 1 | 44.512665 → 5.527284 | 1.045804 → 0.004745 | 107 → 4 |
| AllGather | 2 | 45.733870 → 5.529109 | 2.264517 → 0.011775 | 217 → 14 |
| AllGather | 3 | 43.487713 → 5.528340 | 0.006930 → 0.015975 | 3 → 22 |
| AllGather | 4 | 43.518039 → 5.529246 | 37.997019 → 0.054006 | 2,792 → 202 |
| AllGather | 5 | 43.483781 → 5.528290 | 37.965748 → 0.026756 | 4,034 → 54 |
| AllGather | 6 | 43.486839 → 5.524932 | 37.967937 → 0.012844 | 4,096 → 14 |
| AllGather | 7 | 43.498992 → 5.524076 | 0.092639 → 0.011622 | 26 → 15 |
| AllToAll | 1 | 197.083071 → 24.445141 | 10.838938 → 0.001999 | 324 → 6 |
| AllToAll | 2 | 195.592987 → 24.445369 | 0.254711 → 0.002249 | 11 → 6 |
| AllToAll | 3 | 195.589405 → 24.445369 | 27.417530 → 0.002249 | 892 → 6 |
| AllToAll | 4 | 195.592996 → 24.445369 | 0.254711 → 0.002249 | 11 → 6 |
| AllToAll | 5 | 197.030893 → 24.445369 | 1.701752 → 0.002249 | 28 → 6 |
| AllToAll | 6 | 196.371789 → 24.445369 | 1.038472 → 0.002124 | 20 → 6 |
| AllToAll | 7 | 195.592987 → 24.445369 | 0.254711 → 0.000044 | 11 → 6 |

## 记录来源与核对方法

[逐次核对表](../results/mccl/rail_fct.csv)覆盖 [E3 原始位置 0](../results/mccl/mccl.csv)的两次 Fail2 匹配、[位置 1](../results/mccl/transfer.csv)的四次错位以及[位移实验](../results/mccl/rails.csv)的 28 次错位或重标记。合计 2,576,384 条消息完成记录，逐运行累计 9,537 个 QP 和 1,258 GiB 网络净荷。位置 1 另有 FIFO 控制，四组调度次序对照中有 4 组 FCT 摘要相同。这些记录属于已有实验，同一对称网络的各个位置不能当作独立随机重复。无退化计划、NCCL 等效计划和位置 0 的附加 FIFO 对照均不在核对范围。

1. E3 从对应工作目录的 `command.txt` 提取精确运行名，另外两组按实验键构造完整文件名。逐次检查退出码、运行日志摘要、算法路径、调度次序和 [Fail2 XML](rail_xml.md)。计算 XML 逐方向发送量时，若跨机收发两端本地编号不同，按 PXN 展开本地代理跳。这里的两份计划在重标记前后均为同编号跨机。
2. [前端发送流程](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/AstraSimNetwork.cc#L172-L180)与[通道复用逻辑](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/entry.h#L221-L267)按 GPU 对及通道分配 QP。FCT 记录源和目的地址、端口及消息大小。检查器按四元组识别 QP，逐 GPU 对比较各 QP 的消息条数分布与 XML 中各通道的流水片数。FCT 缺少通道 ID，无法唯一区分同一 GPU 对下发送量相同的两个通道。
3. 每个流水片固定 524,288 字节。核对每个 GPU 的收发总量与运行日志、XML 一致，核对跨机出口块数与慢出口双向字节。原始 FCT 第八列为独立序列化参考值。按两跳传播、9,000 字节净荷和每包 52 字节头部核对本地、健康和降速路径的参考值，依次为 1,614、12,907、87,996 ns。它只辅助核对拓扑，不能当作实测时长或逐包路由证据。
4. [作者的完成回调](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/entry.h#L546-L594)收到消息确认后写一行。复用 QP 的各行共用同一创建时刻，第七列从该时刻累计，不能对这一列直接求平均作为单条消息延迟。核对每个 QP 内的完成时间顺序，全局使用所有行的最大值。

表中 `tx_bytes`、`rx_bytes`、`cross_tx_bytes`、`cross_tx_blocks` 为按 GPU 0–15 排序的空格分隔向量。`slow_last_ack_ns` 记录慢链路双向中最后一条消息的确认时刻。`qp_profile_sha` 对每个物理 GPU 对下各 QP 的消息数进行排序后计算摘要。其余摘要对应 XML、FCT、运行日志和二进制文件。

## 复算

在项目根目录执行 `python3 -m src.rail_fct` 可核对公开表中的来源、数量、时间、负载和置换关系。执行 `python3 -m pytest -q tests/test_rail_fct.py` 可运行小型手工样例。两条命令均不调用仿真器。

原始文件保留在 `runs/mccl` 与 `build/mccl/isolated/simulation` 的本地运行副本中。已有同批日志时，执行 `python3 -m src.rail_fct --raw` 可逐行重算后与已发布表比较。在独立复跑副本内追加 `--write` 可为该批结果重新生成 CSV 和本页。不同复跑批次的运行名、日志摘要及二进制摘要可能变化。离线检查可验证表内约束及汇总，逐行确认必须使用原始日志。

核对表按 UTF-8 与 LF 序列化后的 SHA-256 为 `eaf0d31db74f5cb7a23de189ea5f01105ca78d07344501eeebaa1b2dcc4dd6a9`。

[核对脚本](../src/rail_fct.py) · [网络模型与实验边界](mccl_plan.md)
