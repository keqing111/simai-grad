"""Opening and methods sections of the Chinese research report."""
from __future__ import annotations
from math import isfinite
from functools import lru_cache
import numpy as np
import pandas as pd
from .graphics import network,heatmap,curves
from .study import ROOT,ark_traffic


def percent(v,n=1):
    if not isfinite(v):raise ValueError('no finite estimate')
    return f'{round(v,n) or 0:.{n}f}%'.replace('-','−')


def improvement(ref,new):
    if not 0<ref or not 0<=new or not isfinite(ref+new):raise ValueError('invalid cost')
    return 100*(1-new/ref)


def grid(head,rows):
    def line(row):
        if len(row)!=len(head):raise ValueError('columns')
        return '| '+' | '.join(str(x).replace('|','&#124;') for x in row)+' |'
    return '\n'.join([line(head),'|'+len(head)*'---|',*map(line,rows)])


@lru_cache(None)
def table(name):
    return pd.read_csv(ROOT/'results'/f'{name}.csv')


def paper_rows(frame):
    rates=(1,5,10,15,20,25,30)
    if (len(frame)!=2*len(rates) or set(frame.qps)!=set(rates) or
        frame.seed.nunique()!=1 or not (frame.n==1000).all() or not (frame.scale==1).all()):
        raise ValueError('wrong paper sample')
    out=[]
    for q,pair in frame.groupby('qps'):
        if (set(pair.policy)!={'ecmp','ark'} or len(pair)!=2 or pair.input_sha.nunique()!=1
            or pair.bytes.nunique()!=1):
            raise ValueError('unpaired rates')
        a,b=[pair[pair.policy==k].iloc[0] for k in ('ecmp','ark')]
        out.append(dict(qps=q,ecmp=a.mean_us/1e3,ark=b.mean_us/1e3,
            mean=improvement(a.mean_us,b.mean_us),p95=improvement(a.p95_us,b.p95_us),
            fallback=100*b.fallback_count/b.n))
    return pd.DataFrame(out).set_index('qps')


def screening(b):
    st=table('pilot_stagger').groupby(['policy','delay_ns']).jct_us.mean()
    shift=table('shift').iloc[0]
    stag=[]
    for k,name in [('ecmp','ECMP'),('ark','ARK'),('fixed','固定映射')]:
        ref,new=st.loc[k,0],st.loc[k,shift.delay_ns]
        stag.append([name,f'{ref:,.2f}',f'{new:,.2f}',percent(improvement(ref,new),2)])
    pp=table('pilot_ark').query('qps==25')
    q=pp.groupby('policy').mean_us.mean()
    f=pp[pp.policy=='ark'].fallback_count.sum()/pp[pp.policy=='ark'].n.sum()
    inc=table('pilot_incast').query('fan==16 and cc==1').set_index('distinct')
    ar=table('pilot_collectives').query("ranks==32 and payload==1048576 and algorithm=='rab'").set_index('reduced')
    tp=table('pilot_topology').query("spines==4 and policy=='ecmp'").groupby('placement').mean(numeric_only=True)
    b.page('机制筛选　/　五类预实验','五类通信实验怎样指向同一个问题',f"""
用同一个 SimAI 包级后端切换负载与控制变量。第一轮覆盖 133 次运行，含一次周期标定。以下数字只用于筛选方向。更完整的设置、其他拥塞控制和不利结果见[五条实验线](../docs/pilots.md)。

### 训练通信有可见收益，也有很强的简单对照

两个作业各用 8 个端点，重复 8 次 1 MiB AllReduce。借用 [CASSINI 表 1](https://www.usenix.org/conference/nsdi24/presentation/rajasekaran) 的单瓶颈周期旋转，把第二个作业延迟 **{shift.delay_ns/1000:.3f} μs**。下表是三种子平均作业完成时间，单位 μs，含启动等待。

{grid(['路径策略','同时开始','错峰开始','降幅'],stag)}

固定映射在这个规则化例子里最快。[FORESIGHT](https://networking.ifip.org/2025/images/Net25_papers/1571125810.pdf) 已研究通信时机与路径的联合调整。本实验只验证同周期单瓶颈特例，未实现 CASSINI 的集群放置。

### 再把网络瓶颈逐项拆开

| 实验 | 受控观察 | 对主实验的启发 |
|---|---|---|
| 集合算法 | 32 端点递归折半加倍，单端降速后 {ar.loc[0,'span_us']:.1f} 增至 {ar.loc[1,'span_us']:.1f} μs | 带宽和同步都会影响表现 |
| 拓扑与放置 | 32 端点 Ring 从紧凑换成交错排列，跨叶流量由 {tp.loc['packed','cross_bytes']/2**20:.2f} 增至 {tp.loc['spread','cross_bytes']/2**20:g} MiB | 配对比较须保持输入一致 |
| 接收端拥入 | 16 条 1 MiB 流在 DCQCN 下，集中接收需 {inc.loc[0,'span_us']:.1f} μs，分散需 {inc.loc[1,'span_us']:.1f} μs | 多条上联仍共享目的网卡 |
| KV 迁移 | 缩至 1/256 的 25 QPS 预实验中，ARK 相对 ECMP 平均下降 {percent(improvement(q.ecmp,q.ark),2)}，全忙回退占 {percent(100*f)} | 全忙时仍可优化路径选择 |

> KV 迁移让两个问题可以独立检验。先固定接收端，判断路径是否选得更好。再开放同一小组可行接收端，判断两者一起选能否获得额外收益。
""",'small')
    b.page('相关工作　/　贡献边界','哪些思想可以直接借用，哪些需要验证',"""
[文献地图](../docs/literature.md)首轮整理 37 篇原始论文与预印本，覆盖推理系统、网络机制、集合通信与调度。前 36 篇用于筛选、设计和构造对照，另 1 篇用于短流保护实验。检索以能否隔离研究变量和检验失败情形为标准，未穷尽所有相关工作。

### 从应用约束得到接收端和路径两个决策

| 文献 | 直接采用 | 本实验的范围 |
|---|---|---|
| [ARK，NAIC 2026](https://arxiv.org/abs/2610.41160) | 利用源端口映射到目标脊，预留空闲路径 | 理想原子状态，按论文双叶拓扑测量，另做多叶扩展 |
| [NetKV，预印本](https://arxiv.org/abs/2606.03910) | 按有效字节、层级速率、源端在途量和等候代价选端 | 核对式 2–7 及算例，包级回放采用单网络层级 |
| [Mooncake，FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin) | 请求长度、公开时间戳及前缀块标识 | 作为流量输入，未复刻生产服务调度器 |
| [服务器与路由联合优化，UCC 2013](https://doi.org/10.1109/UCC.2013.84) | 端点和路径相互影响 | 联合这一概念已有先例，本题聚焦同层级逐流决策 |

### 两个直接影响原创性判断的先例

[处理器共享队列的短视分配](https://esa.hi.is/pub/files/hyytia-peva-2011-author.pdf#page=8) 已给出按新流大小截断旧任务剩余量的表达式。[BWR](https://arxiv.org/pdf/1908.09070#page=3) 已按竞争流而非共享链路个数统计干扰，并讨论最慢共享链路。两项均应在方法章节明确引用。

本题可检验的增量是用接纳、完成事件估计各有向链路上的进展，结合新流大小给不同竞争分配代价，再联合比较接收端与路径。主要假设都可以失败。例如，简单计数可能与大小估计打平，或先选最空闲接收端已足够。

### 论文定位

两项贡献共享多机架链路状态。每条 RDMA 队列对只用一条固定路径。带宽分配和拥塞控制由 SimAI 处理，模型计算不参与主组。文献出处见 [BibTeX](../papers/references.bib)。
""",'small')
    b.page('仿真可信度　/　后端与交叉核验','从一次网络请求追到最后一个确认',"""
计算机上只使用 CPU。网络结果来自 [SimAI](https://www.usenix.org/conference/nsdi25/presentation/wang-xizheng-simai) 的包级后端。Python 准备输入和分析输出。C++ 定时入口提交传输，沿用 SimAI 的网络接口、RoCE 数据包、交换机、拥塞反馈和队列对完成事件。

### 渐进验证

| 层级 | 检查内容 | 能排除的问题 |
|---|---|---|
| 原生示例 | 8 个端点，两次 Ring AllReduce 分别为 16 与 64 MiB。896 条队列对记录，每端发送和接收各 140 MiB | 拓扑或输入错误导致的总量偏差 |
| 传输端 | 按最后确认释放回调。包含整包倍数和大于 4 GiB 的长流 | 把本地入队当作完成，或计数截断 |
| 交换机 | 33 组非 INT 对照、3,196 条流，对比原版交换机与修正版 | 修正引起的意外路径或时间变化 |
| 每次运行 | 以源、目的、端口匹配原始 QP 日志，核对字节、启动和完成时间 | 少流、重复完成、决策表与网络日志不符 |
| 主组及启用观察器的扩展组 | 从源叶出口观察实际数据包，核对下一跳和包数 | 选择了目标脊但哈希落到另一条路径 |

### 为什么改后端

HPCC 模式的 INT 元数据起点仍按旧序号长度计算，触发异常。按实际序列化长度修正，限制每交换机至多 128 个物理端口，超出则终止。非 INT 对照的逐流表、QP 和 PFC 日志逐字节一致。HPCC 仅作敏感性测试。修改只作用于独立构建副本。

单次仿真采用一个顺序事件队列，跨实验并行。多线程实现曾出现重复运行不一致，调试数据未纳入汇总。主实验使用 DCQCN、9,000 B 净荷、每跳 500 ns 传播。原字节量组、配对缩放组和释放规则组保留逐 QP 核验，关闭逐包出口观察器。

> 网络流完成时间 FCT 从请求交给调度器开始，到最后确认结束。若有控制等待，一并计入。它不能直接给出首 token 时间、GPU 利用率或线上吞吐率。详见[底层验证](../docs/native-smoke.md)与[实验约定](../docs/experiment_protocol.md)。
""",'small')


def design_pages(b):
    fig=b.figure('paths',network(),'相同脊编号不保证资源相同。左图两条流可并行，右图橙色链路承担两条流。')
    b.page('研究点一　/　固定目的端','全忙时，用剩余需求区分路径',f"""
多机架网络里，按叶交换机对单独预留可能漏掉跨叶对冲突。反过来，整个集群共用一张脊编号表会阻止可以并行的传输。把每条路径拆成四项有向资源，即发送网卡、源叶上联、目的叶下联和接收网卡。

{fig}

### 第一步，估计已经传了多少

每条资源维护在途集合和累计服务时钟。相邻两次事件间，链路的 N 条流按等权分享速率 C。若时间单位为 ns、速率为 Gbit/s，每条流的时钟增加 Δt × C / (8N) 字节。空闲不累计。接纳和收到完成通知时更新。

对一条旧流，取四个资源自接纳起累计服务量的最小值作为进度。初始字节数减去该进度得到估计剩余量 R，未确认完成前至少记 1 B。瓶颈会切换，流也可能因拥塞反馈暂停发送，故该估计可能偏乐观。

### 第二步，估计新流受影响的时长

新流大小为 B。单条链路上用 **8 × [B + Σ min(B, R)] / C** 估计服务时间。新流只需传 B 字节，一条更长的旧流在等权分享期间也至多传 B 字节。该推导要求没有新到达且发送者始终有数据，实际网络通过仿真检验。

固定接收端的 **rescap** 最小化中间两段中较慢一段的估计，平局时先看两段之和，再按种子决定。即使所有路径都有其他流，也能继续比较竞争量。[公式、伪代码对应关系与复杂度](../docs/model.md)
""")
    b.page('研究点二　/　相同可行集合','把对在途流的影响计入选端和选路',"""
上层给出已满足显存与服务限制的解码候选。每个候选 d 可有自己的有效传输量 B 和额外等待 Q。主实验每次给出 4 个候选，B 相同，Q 为零。扩展组再加入前缀复用和外部等待。

### 从 NetKV 得到候选成本

[NetKV 的算例](https://arxiv.org/pdf/2606.03910#page=4)中，5 GB 除以共享后的 2.5 GB/s 等于 2 秒。第二个候选只需传 1 GB，代价为 0.40 秒，外部负载升至 50% 时为 0.64 秒。代码复算三个数。若所有候选同层级、同源且字节相同，这个网络项无法区分不同物理出口。

### 对每个接收端和脊的组合评分

| 代价项 | 估计方式 |
|---|---|
| 接收端的额外等待 | 加入外部给定的 Q，主实验保持零 |
| 新流本身 | 用上一页的链路服务时间，取涉及的四段中的最大值 |
| 对旧流的影响 | 每个共享资源上计算 8 × min(B, R) / C，同一旧流取最大值，再对不同旧流求和 |

**joint+social** 选择三项之和最小的组合。平局时比较四段服务时间之和、候选原始次序和路径的种子顺序。每个请求只选择一次，传输中不换路。

### 手算一组共用四段的流

一条 1.25 MB 流以 100 Gbit/s 理想传输 40 μs，余 0.75 MB。此时来一条同样大小的新流，它自己的时间估计是 160 μs，对旧流增加的时间是 60 μs。若把四段影响直接相加就会计 240 μs。取最大值时保留 60 μs。该数值已用[路由测试](../tests/test_routing.py)核对。

> 总分是局部估计。多跳链路会相互影响，计一次也可能低估代价。消融分别去掉影响项、改成逐段累加和移除进度估计。最终以 SimAI 实际完成事件比较。
""")
    b.page('评估口径　/　预先固定的主要比较','同一批请求，分别回答两个问题',"""
先用 91–93 号种子筛选算法。随后[固定主组和指标](https://github.com/keqing111/simai-grad/commit/d779c2f)，再对 3101–3112 号种子开展确认性评估。初筛、补做的近邻算法对照与拓扑压力测试分列。没有根据结果更换主要基线。

| 实验条件 | 设定 |
|---|---|
| 网络 | 64 端点，8 叶、4 脊，32 个预填充端与 32 个解码端分居两侧，每段 100 Gbit/s |
| 请求 | 每次 1,536 条，泊松到达。首候选固定，另有三个不同的均匀候选 |
| 规模 | 每 token 128 KiB，未缩放时最短 1,000 token 对应 125 MiB。主组把字节和到达间隔同除 128 |
| 负载 | 名义注入速率为源侧上联总速率的 65%。固定传播、包长与拥塞反馈周期不缩放 |
| 主要比较 A | 固定目的，rescap 对按有向叶对随机取空闲脊的 ark_rand。另与按链路流数的 count 比 |
| 主要比较 B | 同样四个候选，joint+social 对先按接收和机架流数选端、再用相同代价选路的 rack+social |

### 统计量与不确定性

每个种子内计算全体请求平均 FCT、P95 和 P99。对各指标用 **1 − 新方法种子均值 / 对照种子均值** 计算降幅。正数表示变快，负数表示变慢。尾部分位数先在每次运行内求取，再对种子求平均。

用同一组带放回的种子索引进行 20,000 次配对重采样，取 95% 百分位区间。对两项主要比较另看 97.5% 区间。共享一个拥塞事件的请求有相关性，不能把所有流都当作独立重复。其他对照只用于解释效应和边界。

### 适用范围

所有方法从空网络启动并保留排空过程。短窗口存在启动偏差，超额负载可能没有稳态。缩放仅保持名义负载。16、64 及 1,024 端点另设原始字节量验证。[实验计划](../docs/experiment_protocol.md)
""",'small')


def ark_pages(b):
    rows=paper_rows(table('paper'))
    sample=ark_traffic(20261212,25)
    sizes=np.asarray([f.size for f in sample])
    tokens=sizes//131072
    peak=rows['mean'].idxmax()
    data=[[str(q),f'{r.ecmp:.2f}',f'{r.ark:.2f}',percent(r['mean'],2),
           percent(r.p95,2),percent(r.fallback)] for q,r in rows.iterrows()]
    chart=b.figure('paper-fct',curves(list(rows.index),[('平均 FCT',rows['mean']),('P95 FCT',rows.p95)],
                   '每秒请求数','ARK 相对 ECMP 的降幅',pct=True,height=344),
                   '同一组 1,000 条请求，仅按目标 QPS 缩放到达间隔。各负载点共享请求序列。')
    b.page('机制复现　/　原字节量','双叶拓扑上重放 ARK 的网络实验',f"""
按 [ARK 第 3–4 节](https://arxiv.org/pdf/2610.41160#page=4)，8 个发送端与 8 个接收端分居两叶，4 台脊交换机，各段 100 Gbit/s。新流取最小空闲脊编号，全部被预留时在所有脊中随机回退。ECMP 对照使用随机起始源端口与原始模拟器哈希。

{grid(['QPS','ECMP 均值 ms','ARK 均值 ms','平均降幅','P95 降幅','回退比例'],data)}

{chart}

### 复现达到什么程度

[原文图 2](https://arxiv.org/pdf/2610.41160#page=5)在 25 QPS 给出平均与 P95 分别下降 **27.3% 和 34.0%**。本次为 **{percent(rows.loc[25,'mean'])} 和 {percent(rows.loc[25,'p95'])}**，平均降幅最高点在 {peak} QPS。30 QPS 时原文给出 13.8% 和 12.4%，本次为 {percent(rows.loc[30,'mean'])} 和 {percent(rows.loc[30,'p95'])}。这里只使用一个种子，不能将差异归因于某一个参数。

采用截断的秩 Zipf 分布，指数 0.7，秩加 999 得到 token 数。该种子平均 {tokens.mean():,.1f} token，合计 {sizes.sum()/1e12:.3f} TB，{(sizes>2**32).sum()} 条流超过 4 GiB。论文给出分布范围和近似均值，未提供相同随机记录。详见[复现原表](../results/paper.csv)。
""",'dense')
    events=table('paper_spines')
    if events.duration_ns.nunique()!=1 or events.origin_ns.nunique()!=1:raise ValueError('different heatmap windows')
    def matrix(k):
        a=events[events.policy==k].pivot(index='spine',columns='bucket',values='avg_active')
        if a.shape!=(4,200):raise ValueError('bad active series')
        return a.to_numpy()
    plot=b.figure('paper-spines',heatmap(matrix('ecmp'),matrix('ark'),events.duration_ns.iloc[0]/1e9),
                  '两种策略共用时间轴和颜色刻度。每格按时间积分后取平均，较深表示同时活跃的传输更多。')
    z=table('paper_occupancy').query('qps==25').set_index('policy')
    obs=[]
    for k in ('ecmp','ark'):
        a=z.loc[k]
        obs.append([k.upper(),int(a.peak_single),int(a.peak_total),percent(100*a.underused_fraction,2),
                    percent(100*a.all_busy_fraction,2)])
    b.page('机制复现　/　路径占用','为什么只盯着空闲路径不够',f"""
{plot}

{grid(['策略','单脊峰值','总并发峰值','有空闲且有碰撞','所有脊活跃'],obs)}

表格用逐流起止事件扫描，峰值是瞬时最大并发。脊编号按实际哈希及下一跳表推算，本组未开启逐包出口核对。时间比例按各自从首个到达到最后完成的窗口计算。并发量表示在途 QP 个数，不代表队列长度或链路利用率。

### 怎样读论文与复现的差距

[ARK 图 3](https://arxiv.org/pdf/2610.41160#page=5)描述 ECMP 的局部峰值约为 18，ARK 约在 8 以下。当前实验按网络阶段请求到达与最终确认计数，时序和切分口径可能与原文不同。全忙回退比例按请求计，和“所有脊活跃”的时间比例分母不同。

每次只有预留所有者能释放对应记录，随机回退流不覆盖记录。控制表是集中式原子状态，没有模拟广播竞态。采用 SimAI 自带的传输控制与哈希实现，没有接入 Vidur 或训练推理时延模型。因而可以检验预留与竞争机制，不能验证原文端到端首 token 结论。

> 扩展到多叶时，将空闲表按有向叶对划分，并加入随机取空闲脊的 ark_rand 对照，以分离优先选择低编号的影响。多叶的这些结果均为本研究的扩展。
""",'small')


def proposal(base=ROOT/'reports'):
    from .document import Book
    b=Book(base)
    b.page('硕士毕业设计　/　选题依据与实验设计','面向分离式推理的跨机架 KV 缓存传输协同调度',"""
预填充端完成计算后，需要把注意力层的键、值缓存送给解码端。多条大流同时经过相同交换机出口或同一张接收网卡，会拉长网络阶段的完成时间。请求到达时已知传输量，有时还可以在几台解码服务器之间选择。这给了网络调度器两个相关的决策机会。

### 研究问题与可检验贡献

| 决策范围 | 拟研究的机制 | 关键对照 |
|---|---|---|
| 一　固定接收端 | 用接纳和完成事件估计在途需求，所有路径都忙时继续分配 | 空闲预留、逐链路计数 |
| 二　联合选端选路 | 复用同一份有向链路状态，在四个候选中计入对已有流的影响 | 先选端再选路、联合计数 |

### 判定标准

首先判断同一批请求的平均网络流完成时间能否稳定下降。再检查 P95、P99、短流和长流、单控制器开销，以及共享网络的训练作业是否受损。若相对简单计数的优势消失，应保留较低开销的规则，并明确有效范围。

> 研究范围限定在数据中心网络。通过 SimAI 仿真验证端到端的网络传输过程，无需 GPU 或历史私有路由数据。可独立改变路径的前提是哈希与下一跳映射已知。可改接收端的前提是服务层已提供可行候选。

### 阅读顺序

第 2–4 页说明五条预实验线、关键文献与仿真校验。第 5–6 页给出两个相关机制。第 7 页说明正式评估方法。本册只引用选题阶段的测量，正式结果另册汇总。
""",'cover')
    screening(b)
    design_pages(b)
    return b


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--pdf',action='store_true')
    proposal().save('proposal',pdf=cli.parse_args().pdf)
