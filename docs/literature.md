# 文献地图与选题依据

**截至 2026 年 12 月 12 日。** 首轮核读 37 份文献，扩展实验新增 22 份，合计 59 条，涵盖系统、拓扑、训练调度、集合算法、网络选路、推理服务。前 36 份用于选题和主实验设计，第 37 份用于短流补充实验。新增文献和与实验的对应关系见[扩展实验](#扩展实验)。按能否用同一包级后端验证核心因果关系来选题。这里的“核读”指核对标题、核心机制、网络边界和与本课题相关的段落。对主线论文另外核对了伪代码、算例和评估条件。后附 [原文下载地址](../papers/sources.tsv) 与 [BibTeX](../papers/references.bib)。这是一项定向调研，不能作为穷尽性查新证明。

## 首轮为什么优先选跨机架 KV 传输

分离式推理将预填充和解码放到不同设备。预填充之后，键值缓存需要跨设备传输。发送者通常知道待传的有效字节数，服务调度器可以确定一小组可用的解码端。网络的可控量因此包括接收端和等价路径。二者共用同一套有向链路状态，正好对应两个相关研究问题。

1. 如果目的端已经确定，能否根据共享物理链路的在途流量分配路径，特别是在没有完全空闲路径时？
2. 如果服务调度器允许几个接收端，先选端再选路会在哪些负载下丢失机会？联合选择带来的额外收益能否覆盖决策成本？

两问均可用真实包、确认和排队事件检验。各端点都属于独立的网络主机抽象。论文写作宜用“分离式推理的 KV 迁移网络阶段”，限定 FCT 的起止及对接收端的假设。前缀复用和计算负载只在明确给出候选输入的对照中改变。

## 核心工作及最近邻

| 文献 | 论文中与本课题相关的内容 | 采用方式与复现边界 |
|---|---|---|
| [SimAI，NSDI 2025](https://www.usenix.org/conference/nsdi25/presentation/wang-xizheng-simai) | 分层的训练通信建模与包级网络后端 | 运行原生样例，在独立副本接入定时流。未将其训练精度结论外推到推理 |
| [ARK，NAIC 2026](https://doi.org/10.1145/3789240.3828750) | §3 算法 1 通过选源端口预留不同脊路径，§4.1–4.2 用两台叶交换机做 KV 回放 | 复现首个空闲编号和全忙随机回退。保留原哈希。把发送端控制表理想化为原子状态。另设按叶对分表、全局表、空闲随机三种对照 |
| [NetKV，预印本 2026](https://arxiv.org/abs/2606.03910) | §III–IV 用层级带宽、同源在途计数、缓存命中、显存和排队成本挑选解码实例 | 复现式 2–7 和单请求候选比较。包级实验为单层级特例，在相同可行性下进一步区分物理路径 |
| [Mooncake，FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin) | KV 缓存组织、分离式服务与工作负载特征 | 引入公开时间戳和输入长度。未复刻其缓存、拒绝、计算和放置策略 |
| [Topology-Aware Data Movement，预印本 2026](https://arxiv.org/abs/2607.28633) | 按互连层级选择传输方式，讨论分层传输和压缩 | 作为邻近选题。这里固定传输协议，只比较同层级内资源 |
| [DualPath，预印本 2026](https://arxiv.org/abs/2602.21548) | 分担预填充与解码两侧的存储读取压力 | 读存储与跨机架转发的瓶颈不同。缺少存储负载校准，不采用为同变量基线 |
| [Loom，预印本 2026](https://arxiv.org/abs/2612.15709) | 智能体工作流依赖和任务关键路径 | 支持考虑突发和尾延迟，但独立 KV 工作负载不代表工作流 DAG 的完成时间 |
| [Ofan，预印本 2026](https://arxiv.org/abs/2610.07230) | 上行决定下行，面向目的地的交换机包级均衡 | 解释为何单看源叶有盲点。课题中保持单 QP 单路径，无逐包交换机调度 |
| [联合服务器选择与路由，UCC 2013](https://doi.org/10.1109/UCC.2013.84) | 跨地域服务请求分配与响应路由之间的耦合 | 服务器和路径联合选择已有先例。课题贡献应限定在同层级 KV 的逐请求冲突建模及实验 |
| [C3，NSDI 2015](https://www.usenix.org/conference/nsdi15/technical-sessions/presentation/suresh) | 用反馈进行数据库副本选择，缓和尾延迟 | 要加入端点负载基线。最少接收流数是可复核的工程对照，未复现完整 C3 |

ARK 的 [PDF 第 1 页](https://arxiv.org/pdf/2610.41160#page=1) 标注 ACM SIGCOMM Workshop on Networks for AI Computing，出版元数据归到 SIGCOMM 2026 论文集。因此正文引用时明确写出 NAIC workshop，避免误称 SIGCOMM 主会论文。预印本标记按所采用的版本，不推断其已通过何种评审。

## 路径代价的直接先例

在主组协议固定后，对“如何根据剩余字节选路”和“如何估计新流对已有流的影响”补查了两条文献线。若在论文中只写服务系统与 ECMP，很容易高估算法的原创范围。

| 文献 | 已有结论及本研究的处理 |
|---|---|
| [Hyytiä 等，Performance Evaluation 2011](https://esa.hi.is/pub/files/hyytia-peva-2011-author.pdf#page=8) | §3.2.2 式 18 说明无后续到达时等权共享队列的总停留时间增量。按新任务大小截断旧任务剩余工作量已有理论依据 |
| [Hyytiä 等，EJOR 2012](https://doi.org/10.1016/j.ejor.2011.09.029) | §2.1 同时讨论候选相关服务量、队列状态以及最短队列、最小剩余工作量、只计当前任务等选择。本文候选缓存命中后需要传输的字节量也不同 |
| [Hyytiä、Aalto 与 Penttinen，2012 完整版](https://arxiv.org/pdf/1203.5040#page=4) | 第三节把停留时间和平均 slowdown 对应到单位权重和原始任务量倒数权重。观察到短流损失后，用后一项动机调整已有流代价。原文的单队列最优性不能直接推广到多跳 RDMA |
| [Noormohammadpour 等，IEEE Communications Letters 2018](https://arxiv.org/abs/1810.00169) | 同速广域网中按共享路径的既有流剩余量选路。相同流即使共享多条边也只计一次 |
| [Noormohammadpour 等，Allerton 2019](https://arxiv.org/pdf/1908.09070#page=3) | 式 1 与式 3 分别按最慢共享边去重或按所有边加和。复算第六节两个手算值，并加入固定接收端与扩展到多接收端的包级对照 |

主张限定为把以上方法放进分离式推理的多机架有向拓扑，用只依赖接纳和完成事件的服务量估计，按候选有效字节量截断干扰，并区分新流自己的多跳瓶颈与既有流的增量。采用单端口固定路径。已有选路、任务分发和内外代价的思想都应单独引用。补充比较的输入、实现、可观察信息和解释范围见 [BWR 对照](neighbors.md)。

## 数据中心网络机制

| 文献 | 机制与取舍 |
|---|---|
| [Hedera，NSDI 2010](https://www.usenix.org/conference/nsdi10-0/hedera-dynamic-flow-scheduling-data-center-networks) | 检测大流、估计需求、集中调度。已知 KV 长度允许在首个包之前分配，减少在线检测依赖 |
| [CONGA，SIGCOMM 2014](https://doi.org/10.1145/2619239.2626316) | 网络侧拥塞反馈和按流段选择路径。我们的控制器没有直接读取交换机队列 |
| [Clove，CoNEXT 2017](https://doi.org/10.1145/3143361.3143401) | 在虚拟化边缘控制负载均衡。提示区分端侧可控性和修改网络设备的成本 |
| [DRILL，SIGCOMM 2017](https://doi.org/10.1145/3098822.3098839) | 交换机上细粒度的随机采样与局部负载感知。两选一为受启发的逐流消融，不是 DRILL 复现 |
| [Hermes，SIGCOMM 2017](https://doi.org/10.1145/3098822.3098841) | 路径退化和失效下的稳健负载均衡。静态降速只检验可见的速率变化，未测在线故障发现 |
| [P-ECMP，NSDI 2025](https://www.usenix.org/conference/nsdi25/presentation/liu-yadong) | ECMP 的精确流量控制受设备、哈希和部署约束。仿真假设哈希和下一跳表已知，实机需补充验证 |
| [FLB，USENIX ATC 2025](https://www.usenix.org/conference/atc25/presentation/hu-jinbin) | 无损网络中细粒度负载均衡与 PFC 可能相互影响。保留 PFC 日志，避免盲目逐包分流 |
| [DCQCN，SIGCOMM 2015](https://doi.org/10.1145/2785956.2787484) | RoCEv2 的端到端拥塞反馈控制。沿用 SimAI 所实现的模式 1。拥塞反馈和初始路径选择可以同时存在 |
| [Meta RoCE，SIGCOMM 2024](https://doi.org/10.1145/3651890.3672233) | 生产 AI 训练的 RoCE 互连、路由和运维经验。用于约束外推范围，不用其生产数字校准模拟器 |

## 训练与集合通信备选

| 文献 | 可复现实验与保留理由 |
|---|---|
| [CASSINI，NSDI 2024](https://www.usenix.org/conference/nsdi24/presentation/rajasekaran) | 表 1 的周期流量旋转。验证单瓶颈、相同周期双作业的特例，启动等待计入作业完成时间 |
| [FORESIGHT，IFIP Networking 2025](https://networking.ifip.org/2025/images/Net25_papers/1571125810.pdf) | 已联合优化通信时机和路由。直接把错峰和选路拼接，创新区分度较弱 |
| [Crux，SIGCOMM 2024](https://doi.org/10.1145/3651890.3672239) | 按 GPU 计算利用的敏感性调度作业间通信。缺少作业的可校准计算轨迹，保留为后备 |
| [Varys，SIGCOMM 2014](https://doi.org/10.1145/2619239.2626315) | 按流组和瓶颈调度。若改为 TP 多分片迁移，需要引入最慢分片完成目标 |
| [StragglAR，预印本](https://arxiv.org/abs/2505.23523) | 探讨慢节点下的高效 AllReduce。用端口降速做动机实验，未复现其算法 |
| [OptCC，预印本](https://arxiv.org/abs/2606.01680) | 在 SimAI 上研究部分带宽受损下的 AllReduce。要进一步复现需表达流水、备用网卡与故障后的带宽分配 |
| [R2CC，预印本](https://arxiv.org/abs/2512.25059) | 多网卡连接迁移和负载重分布。连接中断后的正确恢复不能靠固定低带宽替代 |
| [TACCL，NSDI 2023](https://www.usenix.org/conference/nsdi23/presentation/shah) | 用通信草图缩小集合调度合成空间。可转为 DAG 回放，合成器与运行时约束另需校验 |
| [ForestColl，NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/zhao-liangyu) | 用生成树构造异构网络上的吞吐量优化调度。适合作为异构拓扑方向的强基线 |
| [HeteCCL，NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/hei) | 细化拓扑和带宽，把数据块放入调度步骤。复现要校准分片粒度和执行引擎 |
| [Rail-only，HoTI 2024](https://doi.org/10.1109/HOTI63208.2024.00013) | 训练通信具有结构性，某些场景可省去脊层。控制组只改变两层 Clos 的上联和 rank 排列 |
| [Context Parallelism，MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/hash/78834433edc3291f4c6cbbd2759324db-Abstract-Conference.html) | 长上下文推理中 pass-KV 与 pass-Q 的通信量和计算重叠。只复现通信量不足以支持端到端加速结论 |
| [TASP，预印本](https://arxiv.org/abs/2509.26541) | 序列并行的算子与物理拓扑适配。需区分机内全互连和跨机架交换网络 |

## 已知重合和证伪标准

- 通过源端口控制路径、选择无冲突路径、按负载选择副本、按带宽缩放成本均有既有文献。不能把这些原语分别写成原创。可检验的部分是多叶对的有向冲突状态、饱和后按剩余需求计价、候选接收端与路径对在途流产生的共同影响。
- 接收端可变本身就能获得收益。比较固定路径或 ECMP 不够，还应对照先按接收端在途数选择、再按相同链路代价选路，以及按目的机架总负载破平的版本。
- 如果与简单流计数、同信息两阶段方案相比没有稳定优势，就把复杂估计作为负结果。若收益只在有热点时成立，应将负载边界写进题目和结论。
- 数据来源包括网络论文和公开请求轨迹，缺少真实推理设备测量。论文应明示控制信息代价、时效、缓存可行性和分布式实现都可能影响部署结果。

## 扩展实验

第一轮的 37 条书目之外，本轮增补 22 份可下载原文。[书目](../papers/references.bib)和[原文表](../papers/sources.tsv)共有 59 个一一对应的引用键。表中区分复现的通信规则、经改写的对照和仅用于判断研究边界的论文。计数按可追溯的文献版本统计，同一团队的相近方案不能当作独立验证。

### 叶脊降速与集合通信

| 实验问题 | 论文依据 | 可检验的范围 |
|---|---|---|
| [递归折半加倍](hetero.md)如何安排通信 | [Rabenseifner 与 Adamidis，CUG 2004，§3.2](https://www.cug.org/5-publications/proceedings_attendee_lists/2004CD/S04_Proceedings/pages/Authors/Rabenseifner/Rabenseifner.pdf#page=3)和 [Thakur 等，IJHPCA 2005](https://doi.org/10.1177/1094342005051521) | 复现二次幂参与者的 ReduceScatter、AllGather 伙伴关系、依赖和通信量。不能用包级仿真时间核对 MPICH 的机器实测值。 |
| [按拓扑重排伙伴](hetero_prior.md)应与谁比 | [Mirsadeghi 与 Afsahi，IPDPSW 2016，算法 2](https://www.queensu.ca/academia/afsahi/pprl/papers/IPDRM-2016.pdf#page=4)针对递归倍增 AllGather。[Kitor，硕士论文 2023，算法 4.2](https://queensu.scholaris.ca/server/api/core/bitstreams/0e07c19d-be4b-46e8-9338-48e2172c689c/content#page=85)直接处理 Rabenseifner AllReduce。 | 以 Kitor 的最近邻规则为直接对照，把处理核距离改成两叶之间各路径瓶颈速率之和的倒数。改变距离定义的影响需单独说明。 |
| 能否动态避开拥塞 | [REACT，2026 年预印本](https://arxiv.org/pdf/2609.04417v1#page=7)根据流完成时间重排通信伙伴。[LetFlow，NSDI 2017](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/vanini)在流段之间重新选路。[McClure 等，2026 年预印本](https://arxiv.org/pdf/2608.01707v1#page=6)区分改变路径与改变通信计划。 | 这些工作用于界定范围。当前对照预先给定降速位置，每个 QP 的路径固定，不能衡量故障识别时延或交换机动态改道。 |
| 多路径怎样分片 | [CTCCL，ICS 2025，§3](https://hpcrl.github.io/ICS2025-webpage/program/Proceedings_ICS25/ics25-33.pdf#page=6)建立 QP 与上联的映射并在故障后重新分配数据。 | 比较全部路径均分、只用快路径、按剩余容量分配。把仍能传输的慢路排除是额外假设。计数单位是本轮发起的 QP 传输。 |
| [按轮选择分片](hetero_prior.md)有何先例 | [Jocksch 等，2020 年预印本，§4](https://arxiv.org/pdf/2006.13112v1#page=10)调整通信端口与基数。[PGMPITuneLib，HPC Asia 2018](https://doi.org/10.1145/3149457.3149461)用离线测量选择等价实现。 | 双叶样本给出各类机架对的时间和 QP 数。2% 的余量约束预计轮时长，仍需实测全网超限次数。MPI 端口与 RDMA 队列对没有直接换算关系。 |
| [MCCL 公开实验](mccl_plan.md)能复核什么 | [AdapCC，ICDCS 2024](https://doi.org/10.1109/ICDCS60910.2024.00012)根据连接状态更新通信图。[MCCL，Proc. ACM Netw. 2026](https://doi.org/10.1145/3856969)把测量和计划更新结合。 | 作者公开的 E3 支持比较 AllGather 和 AllToAll 在故障前后使用的预生成计划。E4 模拟 128 个 GPU 上的一个流水段。公开计划无法测出在线求解与切换开销。 |

### 多作业、汇聚、广播和专家分发

| 本地实验 | 论文依据及采用范围 |
|---|---|
| [多作业错峰](stagger.md) | [Themis，ISCA 2022](https://doi.org/10.1145/3470496.3527382)以分块及调整维度顺序均衡多维互连负载。[Symphony，ICNP 2025](https://doi.org/10.1109/ICNP65844.2025.11192450)在运行时协调租户。本地比较预计等待下的维度次序、链路预约和算法选择，未实现这两个系统的调度器。 |
| [多接收端汇聚](incast.md) | [Homa，SIGCOMM 2018，§3.5](https://people.csail.mit.edu/alizadeh/papers/homa-sigcomm18.pdf#page=6)启发接收端限并发。[Sincronia，SIGCOMM 2018，算法 1](https://www.cs.cornell.edu/~saksham/assets/pdf/sincronia.pdf#page=4)提供同步批次的 BSSI 排序。整条 QP 受 ACK 依赖约束，无法抢占，不能沿用原论文的近似保证。 |
| [汇聚流错开发送](incast.md) | [ExpressPass，SIGCOMM 2017](https://doi.org/10.1145/3098822.3098840)在发送前分配逐包信用。[Canel 等，IMC 2024，第 6 页](https://www.cs.cmu.edu/~srini/papers/papers/2024-Canel-imc/2024-Canel-imc.pdf#page=6)讨论将突发流量分批。本地按整条流预排最早发送时刻，省略逐包信用与动态调速。 |
| [权重广播](fanout.md) | [RDMC，DSN 2018，图 3 和 §4.4](https://research.cs.cornell.edu/Quicksilver/public_pdfs/RDMC.pdf#page=4)给出二项式流水转发规则。[λScale，预印本 v3，图 4](https://arxiv.org/pdf/2502.09922v3#page=5)和 [FaaScale，MLSys 2026，算法 1](https://proceedings.mlsys.org/paper_files/paper/2026/file/6e32c247076c2c0fb381e022c02d2c78-Paper-Conference.pdf#page=5)提供模型分发背景。两文按一组相关工作理解。实验只测单源分发片段，不涵盖多源并行、模型加载或首个 token 的延迟。 |
| [MoE 跨机架分发](exchange.md) | [Ethereal，扩展版 v2，§3.2](https://arxiv.org/pdf/2407.00550v2#page=7)先均摊完整流，再拆剩余流。本地每对机架 8 条消息能在 4 条路径上整除，故只检验第一步。Ofan 的合成负载只覆盖一次分发，不能用于推断整体模型吞吐。 |

### 版本核对

- 预印本使用本次实际阅读版本的年份。λScale 于 2025 年首次发布，引文对应 [2026 年 3 月的 v3](https://arxiv.org/abs/2502.09922v3)。Ethereal 于 2024 年首次发布，引文对应 [2025 年 2 月的 v2](https://arxiv.org/abs/2407.00550v2)。
- FaaScale 的[会议书目](https://proceedings.mlsys.org/paper_files/paper/2026/hash/6e32c247076c2c0fb381e022c02d2c78-Abstract-Conference.html)与[官方 BibTeX](https://proceedings.mlsys.org/paper_files/paper/786-/bibtex)列有 Zirui Wang，正式 PDF 首页未列该作者。本表按会议书目录入。
- Kitor 的[学校永久链接](https://hdl.handle.net/1974/31584)可用于定位学位论文。若自动下载收到 HTML，可从学校页面下载原文并保存为 `papers/local/Kitor.pdf`。核对版本共 157 个 PDF 页面，图 4.1 在 PDF 第 84 页，算法 4.2 在第 85 页。
