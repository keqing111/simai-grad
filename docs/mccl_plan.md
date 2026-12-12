# MCCL 作者实验与降速叶脊实验如何对照

**这份文档记录作者配置、公开参考值和从 XML 推出的可检验预测。** 下列数字均未使用本项目的仿真结果。复现时应保留作者原始对照，再把新增变体单独统计。

[MCCL 论文第 5–7 页](https://arxiv.org/pdf/2610.17091#page=5)说明了自定义集合计划的 SimAI 校验、运行时观测与调度更新。[作者发布说明](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/ARTIFACT.md)提供预生成的 NCCL 等效及 MCCL 计划和回放器，不包含 MCCL 计划综合器及 H200 原型。使用已有计划可以复核故障前后执行时间，不能据此测量探测、求解和热切换的代价。

## 版本与复核入口

采用 [SimAI 作者分支的发布版本](https://github.com/NetMeasurements-Team/SimAI/tree/3808dd2e0a2dc9d17b4e22a2cad5653061419102)，标签 `conext26-ae-v1` 对应提交 `3808dd2e0a2dc9d17b4e22a2cad5653061419102`。其中 [SimCCL](https://github.com/NetMeasurements-Team/SimCCL/tree/99b2f3874ace45ca34257a941b05091f05c244e9) 为 `99b2f387`，ns-3 子模块为 `0ebcacb3`。本项目原有的 SimAIReplay 采用另一份代码与拓扑，输出和构建目录应相互隔离。

在已构建的作者版本根目录内，以下为[实验驱动](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/artifact/run.sh)支持的命令。可以先单组执行，`all` 包含全部四组。使用不同的空输出路径，驱动遇到已存在的目录会退出。

```bash
# 可先做 4 次快速回放，正式运行数不重复加这 4 次
bash artifact/run.sh smoke -j 1 -o artifact/results/check
# 四组共 78 次
bash artifact/run.sh all -j 1 -o artifact/results/full
python3 artifact/summarize.py artifact/results/full
```

如需拆开，命令中的 `all` 依次换为 `equiv`、`single`、`mccl`、`e2e` 并更换输出路径。单独复核 E3 中的无故障和 Fail2 可用 `bash artifact/run.sh mccl -j 1 -f no_failure,failure_2 -o artifact/results/pair`。从脚本构建时 `bash scripts/build.sh -c ns3 -j 2` 默认选 SimCCL v2.30，直接调用顶层 CMake 的默认值可能不同。作者默认会在 `/etc/astra-sim/` 读写文件，应记录工作区内的日志路径适配及所用二进制摘要。作者估计构建需要约 3 GB 磁盘，E4 单实例可达 3 GB 内存。并发数和保留的输出要按整个项目磁盘与当前可用内存控制。

## 四组实验分别回答什么

| 组别 | 运行数及输入 | 关键区分 | 校验目标 |
|---|---|---|---|
| E1 等价性 | 16 个 GPU，AllGather / AllToAll，256 MiB / 1 GiB，四种网络，每格两条执行路径，共 32 次 | [专用脚本](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/tests/ns3/msccl-nccl-equivalence/run.sh)设置 `SIMAI_PROTO_AWARE=0`，关闭分块流水。比较原生 `ncclFlowModel` 与 NCCL 等效 XML | 16 对完成时刻逐纳秒相等，且两条路径都实际命中。只比较仿真器内部一致性 |
| E2 固定计划 | E1 的 16 个条件，只有 NCCL 等效 XML，共 16 次 | 恢复 512 KiB 流水片。输入大小和故障同 E1，运行语义不同 | 同一集合、同一大小的故障时间除以健康时间 |
| E3 预生成计划 | 16 个 GPU，2 GiB 名义输入，AllGather / AllToAll。健康时两份计划，三种故障时各三份，共 22 次 | 比较 NCCL 等效、健康网络合成的 MCCL 计划、针对当前故障合成的 MCCL 计划。健康状态没有独立的第三份 | 复核作者的带宽倍数，另比较两份 MCCL 计划以区分故障匹配收益 |
| E4 DeepSeek-671B | 16 个节点、每节点 8 个 GPU。Transformer 与梯度同步两部分、四种网络，共 8 次 | 实际仿真 128 个 GPU 上的一个流水段。工作负载中全局规模 2,048，PP=16、EP=64、TP=1。使用 NCCL 等效计划 | 依作者公式重构一次批处理时间。这里没有 2,048 GPU 同时运行的测量，也没有 MCCL 对照组 |

E1–E4 都由单实例参数 `-t 1` 运行，使用 `AS_PXN_ENABLE=1` 和 `AS_SEND_LAT=3000`（ns）。E2–E4 取消 `SIMAI_PROTO_AWARE` 设置。若调用环境遗留了 `AS_PROTO_AWARE=0`，SimCCL 可回退到旧变量，复跑前应清除。详细流转储默认关闭。[网络配置](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/inputs/config/SimAI.conf)设置 `CC_MODE=1`、9,000 字节包净荷、32 MiB 缓冲、PFC、QP 复用和高优先级 ACK，禁用主机自动多 QP 拆分与交换机逐包喷洒。故障状态由输入拓扑指定，在整个仿真期间保持不变。

### 故障究竟落在哪里

根据[单集合拓扑](https://github.com/NetMeasurements-Team/SimAI/tree/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/inputs/topo/single_collective)和[训练拓扑](https://github.com/NetMeasurements-Team/SimAI/tree/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/inputs/topo/end_to_end/HPN)逐行对照。两类拓扑分别有 2 和 16 个节点，每节点一台 NVSwitch。不同节点的同编号本地 GPU 共用同一条 rail 对应的交换机。单集合文件中 GPU 0 对应 NVSwitch 16 和交换机 18，训练文件中对应 128 和 144。下表只列与 GPU 0 相连的两条链路，其余保持健康。

| 输入 | GPU 0 ↔ NVSwitch（Gbit/s，µs） | GPU 0 ↔ ToR（Gbit/s，µs） |
|---|---:|---:|
| no_failure | 2880，0.025 | 400，0.5 |
| failure_1 | 800，0.025 | 400，0.5 |
| failure_2 | 2880，0.025 | 50，0.5 |
| failure_3 | 50，1.5 | 100，1.5 |

Fail3 同时改变两条链路的速率和时延，不能单独归因给一个参数。E1–E3 的两个节点之间没有四条可自由选择的脊路径，原实验的通信代价涉及代理 GPU、本地交换和不同 rail。与本项目[叶脊 AllReduce](hetero.md)的 4×100 Gbit/s 上联、每叶 4 个独立端点、无 NVSwitch 的模型差距较大。

## 怎样复核作者结果

以下仅由[作者发布的预期表](https://github.com/NetMeasurements-Team/SimAI/tree/3808dd2e0a2dc9d17b4e22a2cad5653061419102/artifact/expected)和[汇总脚本](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/artifact/summarize.py)重算。复现时另用本地 `results.csv` 逐行比较。对 E2–E4，核对 `SUCCESS`、模拟时间、实际匹配的 XML 和无回退标记。退出码 0 不能保证选择了正确的自定义计划。E3 还有 `schedule_file` 列，E4 每个进程会用多种集合，需要检查日志中的全部匹配记录。每行的 `wall_seconds` 只表示宿主机耗时。

- **E1。** [参考表](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/artifact/expected/E1-equivalence.csv)为 16/16 对完全相等。以 256 MiB 健康 AllGather 为例，两条路径均为 735,808 ns。E2 开启流水后的同名条件为 756,638 ns，合并统计将丢失配置差异。
- **E2。** [参考表](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/artifact/expected/E2-single.csv)中，1 GiB AllGather 的 Fail1、Fail2、Fail3 分别约为健康时间的 3.46、6.99、55.89 倍，同大小 AllToAll 为 1.00、8.00、14.03 倍。
- **E3。** 对同一名义输入，[作者](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/artifact/expected/E3-mccl.csv)以 NCCL 时间除以所测计划时间，得到相对总线带宽。还应比较同一物理故障下健康计划与匹配计划的时间比。两种分母相同，分子分别取 NCCL 和 MCCL 健康计划。NCCL 的[系统文件](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/inputs/system/nccl.txt)为 FIFO，MCCL 的[系统文件](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/inputs/system/mccl-failure_2.txt)为 LIFO。后一个比值保持了优先级设置一致。仅从配置差异无法判断它对单集合时长的实际影响。
- **E4。** 一批的重构时间为 `(3 × 16384 / 128) × Transformer 时长 + 梯度阶段时长`，亦即 `384 × T_transformer + T_grad`。[作者参考表](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/artifact/expected/E4-e2e.csv)对应健康、Fail1、Fail2、Fail3 分别为 18.663、18.693、102.819、99.453 秒。公式没有计入在线求解器或新建连接的额外开销。

| E3 集合 | 故障 | NCCL / 匹配计划 | 健康计划 / 匹配计划 |
|---|---|---:|---:|
| AllGather | Fail1 | 1.469 | 1.293 |
| AllGather | Fail2 | 7.379 | 7.085 |
| AllGather | Fail3 | 3.009 | 2.652 |
| AllToAll | Fail1 | 1.000 | 1.300 |
| AllToAll | Fail2 | 7.112 | 7.112 |
| AllToAll | Fail3 | 2.786 | 4.176 |

### 2 GiB 的含义

单集合负载文件使用 2,147,483,648 字节。[SimCCL 的块长计算](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/MockNcclGroup.cc#L1038)以输入字节数整除 XML 的 `nchunksperloop`。AllGather 的每个源贡献名义 128 MiB。健康 MCCL AllGather 使用 80 个块，每块向下取整到 26,843,545 字节，合计少 48 字节，每源少 3 字节。复核时保留作者输入，另披露此舍入。AllToAll 的每个 GPU 有 16 个输入分块，128 MiB 对应一个目的分块，其中一个本地保留。不能把每个 GPU 的总远端输出记为 128 MiB，也不能把 XML 步数、流水分片数、仿真 QP 数视为相同量。

## 让计划与故障错位，做一次可证伪的对照

E3 提供了一条无需新求解器的验证路径。用 Fail2 匹配计划保持 XML 不变，只在新拓扑副本中把 50 Gbit/s 从 GPU 0 ↔ 18 移到 GPU 1 ↔ 19，将原链路恢复至 400 Gbit/s，两条时延均保留 0.5 µs。两个物理布局只差 rail 编号置换。两个布局下均运行同一份 NCCL、健康 MCCL、Fail2 MCCL 计划，各跑 AllGather 和 AllToAll。原位六个格子可复用 E3，错位另加六个格子。不要修改作者原始输入，也不要只换消息标签而不改真实物理速率。

**运行前预测。** 按[作者 PXN 代理规则](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/MockNcclGroup.cc#L1224)，跨节点发送从源节点内与目的 GPU 本地编号相同的 GPU 出口发出。对 [Fail2 的 XML](https://github.com/NetMeasurements-Team/SimAI/tree/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/inputs/msccl/mccl/failure_2/priority-9)逐发送步骤汇总，第一台服务器各出口承担的跨节点净荷如下。最低时间只计算慢出口的单向序列化，未计入其他链路瓶颈、包头、排队、发送时延或数据依赖。

| 集合 | GPU 0 出口 | GPU 1 至 7 各出口 | 若慢出口移到 GPU 1，序列化下界 |
|---|---:|---:|---:|
| AllGather | 32 MiB | 256 MiB | 42.94967296 ms |
| AllToAll | 128 MiB | 1152 MiB | 193.27352832 ms |

从作者版本根目录执行以下只读检查即可复核预测。代码只对这两份 XML 的发送、接收和拷贝步骤适用。

```python
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

plans = Path("astra-sim-alibabacloud/inputs/msccl/mccl/failure_2/priority-9")
for path in sorted(plans.glob("*.xml")):
    algo = ET.parse(path).getroot()
    unit = (1 << 31) // int(algo.get("nchunksperloop"))
    sent, received, egress = Counter(), Counter(), Counter()
    for gpu in algo.iter("gpu"):
        u = int(gpu.get("id"))
        for tb in gpu.iter("tb"):
            for step in tb.iter("step"):
                op = step.get("type")
                assert op in ("s", "r", "cpy") and step.get("cnt") == "1"
                if op == "r":
                    received[int(tb.get("recv")), u] += 1
                if op != "s":
                    continue
                v = int(tb.get("send"))
                sent[u, v] += 1
                if u // 8 != v // 8:
                    egress[8 * (u // 8) + v % 8] += unit
    assert sent == received
    print(path.name, [egress[i] / 2**20 for i in range(8)], egress[1] * 8 / 50e6)
```

若错位后匹配计划仍和原位一样快，应先检查哪份拓扑和 XML 被读取，再查 PXN、数据块长度和实际出口。若错位后退化，支持的结论仅为该负载的重优化收益依赖准确的故障位置。

## 与本项目方案形成闭环

1. 用 E1 确认独立回放路径，用 E2 检查固定计划何时受损，用 E3 和错位变体检验位置匹配。把作者的 XML 作为可复用执行计划和故障敏感性样本。E4 只作为固定计划在更大训练环境中传播影响的实例。
2. 在叶脊 AllReduce 环境中独立固定输入和拓扑，交叉改变真实慢脊、排布所见慢脊与分片所见慢脊。分别比较仅换伙伴、仅换分片、两者均换和两者均不换。若模仿论文的静态 ReduceScatter、可变 AllGather，应保持归约后各 rank 所持分块与 AllGather 依赖一致，最简对照是仅允许后半段改路径分片，整场不改 rank 顺序。
3. 若要与作者预生成计划做同台比较，需把拟比较方法约束为同一 16 GPU、同一 rail 图和同一集合的可行 XML，给各方案相同的发送开销、代理规则、协议、负载及计时方式。作者固定版本的 [AllReduce 生成函数](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/MockNcclGroup.cc#L2108)关闭 MSCCL 自定义路径。直接替换 AllReduce 的 XML 不能实现该对比。两节点没有可搜索的机架伙伴排列，更不能用 E3 的带宽倍数给叶脊 AllReduce 排名。
