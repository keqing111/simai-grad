"""Scale, payload fidelity, stress tests, and a controller-cost sensitivity analysis."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .evaluate import resampling
from .review import table,percent,grid,improvement
from .findings import study,gain,compare,ci,A,B,CA,CB
from .graphics import curves
from .fabric import MEAN_BYTES


def cases(df):
    return [x for i,x in df.groupby('case')]


def series(df,pair,metric='mean_us'):
    return [gain(x,pair,metric) for x in cases(df)]


def summary(d,pair):
    r=compare(d,pair)
    return [percent(r['gain_pct']),ci(r),percent(gain(d,pair,'p95_us')),f"{r['wins']}/{r['pairs']}"]


def extra_time(frame):
    """A constant extra critical-path delay would cancel the network saving at this value."""
    ref,new=B
    pairs=compare(frame,B)['pairs']
    cols=['mean_us','schedule_mean_ns','schedule_p50_ns']
    d=frame[frame.policy.isin(B)]
    values=d[cols].to_numpy(float)
    if pairs<2 or not np.isfinite(values).all() or values.min()<0:
        raise ValueError('missing paired observations or decision timings')
    a,b=[d[d.policy==k].set_index('seed')[cols].sort_index() for k in (ref,new)]
    delta=(a.mean_us-b.mean_us).to_numpy()
    low,high=np.quantile(delta[resampling(pairs)].mean(axis=1),[.025,.975])
    return dict(saving=delta.mean(),low=low,high=high,
                extra_mean=(b.schedule_mean_ns-a.schedule_mean_ns).mean()/1000,
                extra_p50=(b.schedule_p50_ns-a.schedule_p50_ns).mean()/1000)


def extra_time_page(book):
    def fmt(v):return f'{round(v,2) or 0:,.2f}'.replace('-','−')
    rows=[]
    for tag in ('load','shape'):
        for d in cases(study(tag)):
            x=d.iloc[0]
            kind={'uniform':'均匀','hot':'热点','burst':f'每批 {int(x.burst)}'}[x['shape']]
            r=extra_time(d)
            rows.append([kind,f'{x.load:.2f}',fmt(r['saving']),fmt(r['low'])+' 至 '+fmt(r['high']),
                         fmt(r['extra_mean']),fmt(r['extra_p50'])])
    book.page('部署边界　/　事后分析','联合选择能容纳多少额外等待',f"""
两阶段和联合选择都能用四个候选接收端。先对每个种子，用两阶段的平均 FCT 减去联合选择的平均 FCT，再对八个种子求平均。如果只给联合方法的每个请求增加一段固定等待，且不改变发包、反馈与后续竞争，那么**网络节省**正好是能抵消这段等待的预算。负数说明未加等待时就更慢。

### 网络时间与本机决策计时，单位 μs

{grid(['流量','负载','网络节省','95% 配对区间','均值增量','P50 增量'],rows)}

区间按种子配对重采样。相同类型的各档共用种子，突发组的批量按请求数计。不同档位的窗口都含 1,024 个请求，字节和间隔同除 128。不能由这些离散点推出通用的负载切换阈值。

### 为什么不能直接扣掉最后两列

最后两列是本机单次决策的耗时增量，用联合减去两阶段。先在各次运行内取均值或中位数，再对种子求平均。并发仿真时本机抢占会拉高均值，差值也可能为负。这些测量未进入网络事件队列，不能当作线上延迟。

如果处理发生在发包前，串行排队和状态过期会改变后续的选路与争用。下一页在 SimAI 中直接改变这些时延，用另一批种子检验影响。[均匀负载](../results/load.csv) · [热点与突发](../results/shape.csv)
""",'dense')


def size_page(book,scale=None,wide=None):
    if scale is None:scale=study('scale')
    if wide is None:wide=study('scale2k')
    xs=[int(d.iloc[0].hosts) for d in cases(scale)]
    lines=[('A 对预留',series(scale,A)),('A 对计数',series(scale,CA)),('B 对两阶段',series(scale,B))]
    graph=book.figure('scale',curves(xs,lines,'端点数（按规模等距排列）','平均 FCT 降幅',
                       pct=True,categorical=True,height=355),
                     '每叶 8 个端点、4 脊。负载目标 0.65。按请求数增加样本，保持字节和到达间隔同除 256。')
    rows=[]
    for d in [*cases(scale),wide]:
        v=d.iloc[0]
        adopted=d[d.policy==B[1]]
        rows.append([f"{int(v.hosts):,}",f"{int(v.n):,}",f"{adopted.active_sources.mean():.1f}",
                     f"{adopted.active_decoders.mean():.1f}",*[percent(gain(d,x)) for x in [A,CA,B]]])
    book.page('规模扩展　/　包级模拟','扩大拓扑后，机会和约束同时变化',f"""
{graph}

{grid(['端点','请求/次','实际源','实际目的','A 对预留','A 对计数','B 对两阶段'],rows)}

上表后三列为平均 FCT 降幅。实际源与目的为联合方案每次触达的不同主机数量，再对种子求平均。配置的端点总数包括预填充和解码两侧。每条传输只走一个脊。

### 单列 2,048 端点的拓扑变化

最大组使用 128 个叶、每叶 16 个端点和 8 个脊，保持 2 比 1 超额订阅。每次 16,384 条请求，共 5 个种子。A 对随机空闲预留的 P95 降幅是 {percent(gain(wide,A,'p95_us'))}，B 对两阶段的 P95 降幅是 {percent(gain(wide,B,'p95_us'))}。拓扑度数发生变化，故单列在表末，不接到上面的曲线上。

各规模都从空网络开始，样本长度、并发程度与叶间组合空间会一起变化。仿真器能配置这些主机，不能据此声称有相同规模的真实加速卡。见[规模表](../results/scale.csv)与[扩展拓扑](../results/scale2k.csv)。
""",'dense')


def full_page(book):
    a,d,c=[study(k) for k in ('unscaled16','unscaled64','largefull')]
    pairs=[('16','A 对 ARK',a,('ark','rescap')),('16','A 对计数',a,CA),
           ('16','B 对两阶段',a,B),('64','A 对预留',d,A),('64','A 对计数',d,CA),
           ('64','B 对两阶段',d,B),('64','B 对联合计数',d,CB),
           ('1,024','A 对预留',c,A),('1,024','B 对两阶段',c,B)]
    rows=[[n,label,*summary(df,p)] for n,label,df,p in pairs]
    m=c[c.policy==B[1]]
    values=[]
    for group in [a,d,c]:
        r=group.groupby('policy').mean_us.mean()/1000
        values.append([f"{int(group.iloc[0].hosts):,}",*[f'{r[k]:.1f}' for k in (
            'ark' if group is a else 'ark_rand','rescap','rack+social','joint+social')]])
    book.page('原始载荷　/　不缩放字节或间隔','保留每 token 128 KiB 后的结果',f"""
每次注入 1,000 条请求。16 端点直接采用 ARK 的双叶条件与 25 QPS，基准用原始最小编号。其他两组目标负载 0.65，按叶对随机预留。下表给出平均降幅及其配对区间，另列 P95 和种子胜出数。

{grid(['端点','对照','平均降幅','95% 区间','P95 降幅','胜出'],rows)}

### 平均 FCT 的实际量级，单位 ms

{grid(['端点','路径预留','rescap','两阶段','联合选择'],values)}

16 端点首个种子与论文复现的 25 QPS 重复。不同入口的 ECMP 和 ARK 对齐只用于一致性检查。64 端点使用 6 个种子，与每次 1,536 条请求的主组在种子和请求数上均不同。下一页用同一批 1,000 条请求的配对副本隔离缩放影响。

### 1,024 端点的短窗口

在这个补充压力组，联合方法每次平均触达 {m.active_sources.mean():.1f} 个源端和 {m.active_decoders.mean():.1f} 个目的端。单次实际传输 {m.bytes.min()/1e12:.2f} 至 {m.bytes.max()/1e12:.2f} TB。只使用 3 个配对种子，区间离散且启动排空效应明显。它不能替代长时稳态结论。[16 端点](../results/unscaled16.csv)、[64 端点](../results/unscaled64.csv)、[1,024 端点](../results/largefull.csv)
""",'small')


def load_steps(d,pair=B):
    """Adjacent differences in percentage points, resampling shared seeds together."""
    out=[]
    previous=None
    for block in cases(d):
        r=compare(block,pair)
        if r['pairs']<2 or block.load.nunique()!=1:raise ValueError('invalid load group')
        load=float(block.load.iloc[0])
        x=block[block.policy==pair[0]].set_index('seed').sort_index()[['n','bytes']]
        costs=block.pivot(index='seed',columns='policy',values='mean_us').loc[x.index,list(pair)]
        a,b=costs.to_numpy(float).T
        ids=resampling(len(x))
        draws=100*(1-b[ids].sum(axis=1)/a[ids].sum(axis=1))
        effects=100*(1-b/a)
        if previous is not None:
            last,keys,mean,rep,per_seed=previous
            if load<=last or not x.equals(keys):raise ValueError('unmatched load inputs')
            lo,hi=np.quantile(draws-rep,[.025,.975])
            out.append(dict(start=last,end=load,change=r['gain_pct']-mean,low=lo,high=hi,
                            decreased=int((effects<per_seed).sum()),pairs=len(x)))
        previous=load,x,r['gain_pct'],draws,effects
    return out


def load_page(book,d=None):
    if d is None:d=study('load')
    x=[f'{g.iloc[0].load:.2f}' for g in cases(d)]
    lines=[('A 对预留',series(d,A)),('A 对计数',series(d,CA)),('B 对两阶段',series(d,B)),
           ('B 对联合计数',series(d,CB))]
    plot=book.figure('offered',curves(x,lines,'相对于源侧上联总容量的名义负载','平均 FCT 降幅',
                          pct=True,height=363),
                      '每行使用同样的 8 个种子。改变到达率，保留输入长度分布和拓扑。超过 1 时只比较有限窗口。')
    rows=[]
    for name,block in zip(x,cases(d)):
        rows.append([name,*[percent(gain(block,p))for p in [A,CA,B,CB]],percent(gain(block,B,'p95_us'))])
    def regression(pair):
        names=[k for k,y in zip(x,series(d,pair)) if y<0]
        return '、'.join(names) if names else '本组未观察到'
    comparison=''
    for step in load_steps(d):
        if (step['start'],step['end'])==(.80,.95):
            comparison=(f"从 0.80 到 0.95，联合相对两阶段的平均降幅变化为 {step['change']:.2f} 个百分点，"
                        f"95% 配对区间为 {step['low']:.2f} 至 {step['high']:.2f}。"
                        f"{step['pairs']} 个种子中有 {step['decreased']} 个降幅减小。"
                        "这是[事后比较](../docs/load.md)，两档使用同一组重采样索引。")
    book.page('负载边界　/　均匀选端，泊松到达','从轻载到超载，比较基线会改变判断',f"""
{plot}

{grid(['负载','A 对预留','A 对计数','B 对两阶段','B 对联合计数','B 对两阶段 P95'],rows)}

### 强基线可以在哪些条件下反超

相对逐链路 count，固定目的方案出现负平均降幅的名义负载为 **{regression(CA)}**。相对 joint+count，联合方案出现负平均降幅的名义负载为 **{regression(CB)}**。这里只列离散采样的符号变化，不把相邻两点当作严格的切换阈值。

{comparison}

每个单元 1,024 个请求。1.10 的名义输入速率大于上联合计容量，排空前的积压会受窗口长度影响。对长期超载应联用准入或限流。详见[负载扫描](../results/load.csv)。
""",'small')


def shape_page(book):
    d=study('shape')
    c=study('choices')
    rows=[]
    for x in cases(d):
        r=x.iloc[0]
        label=f'热点 {r.load:.2f}' if r['shape']=='hot' else f'每批 {r.burst}'
        rows.append([label,*[percent(gain(x,p)) for p in [A,CA,B,CB,('joint+rescap',B[1])]]])
    choices=[]
    for y in cases(c):
        v=y.groupby('policy').mean(numeric_only=True)
        choices.append([str(y.iloc[0].choices),f'{v.loc[B[0],"mean_us"]/1e3:.3f}',
                        f'{v.loc[B[1],"mean_us"]/1e3:.3f}',percent(gain(y,B)),
                        percent(gain(y,CB)),percent(100*v.loc[B[1],'moved']/y.iloc[0].n)])
    book.page('负载边界　/　热点与候选数量','当解码端集中，选四个候选意味着什么',f"""
热点场景中，首个候选有 62.5% 概率落到前四分之一的解码端，后续候选按相同规则去重抽样。突发场景把一批相邻请求的到达时刻合并到第一条，保持请求次序。表内为平均 FCT 降幅，最后一列对照是 joint+rescap。

{grid(['条件','A 对预留','A 对计数','B 对两阶段','B 对联合计数','B 对联合余量'],rows)}

热点子集的名义负载是全局的 2.5 倍。固定接收端且全局负载高于 0.40 时，热点子集可能长期超载。此时改路不改变目的机架总接收需求。若允许换端，收益还取决于候选中是否真的有可用的其他目的机架。

### 限制候选数量

{grid(['候选数','两阶段 ms','联合 ms','B 对两阶段','B 对联合计数','换端比例'],choices)}

同一随机种子下候选集逐步扩展，第一候选、源端、到达和字节量都固定。一个候选时 rack+social 与 joint+social 应退化为相同选择。换端比例按实际目的端与首选不同的请求计算。

候选来自可行集合。生产系统还需要检查显存、模型版本、批量容量和服务队列。本组未模拟候选发现与计算开销。参见[热点和突发](../results/shape.csv)与[候选数量](../results/choices.csv)。
""",'small')


def fabric_page(book):
    d=study('fabric')
    names=['各叶一条上联减半','每叶 16 端点、8 脊','每叶 8 端点、8 脊','每叶 8 端点、2 脊',
           '每跳 2 μs','400 Gbit/s','净荷 4,096 B','HPCC','DCTCP']
    blocks=cases(d)
    if len(blocks)!=len(names):raise ValueError('fabric cases')
    rows=[]
    for name,x in zip(names,blocks):
        rows.append([name,percent(gain(x,A)),percent(gain(x,CA)),percent(gain(x,B)),
                     percent(gain(x,B,'p95_us')),f"{int(x.pfc_pause.sum()):,}"])
    hp=compare(blocks[7],CA)
    joint=[compare(d,B) for d in blocks]
    book.page('网络条件　/　拓扑与反馈机制','换速率、包长或拥塞控制后再测一次',f"""
默认 64 端点，每叶 8 端点、4 个脊，链路 100 Gbit/s，每跳 500 ns，净荷 9,000 B，DCQCN。每行 6 个策略、同样的 5 个种子，行内逐请求配对。每次 1,024 条请求，字节和到达间隔同除 128，名义负载 0.65。

{grid(['网络条件','A 对预留','A 对计数','B 对两阶段','B 的 P95','暂停记录'],rows)}

前三个百分数均为平均 FCT 降幅，第四个为 B 对两阶段的 P95 降幅。最后一列为该行所有运行的 PFC 暂停事件计数之和，不能按该列直接解释两种方法的差异。仅靠没有记录到暂停也无法断言没有排队。

### 拓扑变化还改变了什么

速率或上联数改变时，名义到达率按源侧上联标称容量等比例调整。每叶 8 端点和 8 个脊时接入与上联同速，2 个脊时超额订阅升至 4 比 1。降速组把各叶指定上联调至 50 Gbit/s，调度器事先知道降速位置，而名义到达率没有随之降低。没有模拟故障发现与收敛。

### 拥塞控制的解释范围

九档中，联合选择对两阶段的平均降幅介于 {percent(min(r['gain_pct'] for r in joint),2)} 和 {percent(max(r['gain_pct'] for r in joint),2)}。HPCC 组固定端对计数的平均降幅为 {percent(hp['gain_pct'],2)}，95% 区间为 {ci(hp)}，仅 {hp['wins']} 个种子胜出。HPCC 使用[修正后的 INT 解析](../docs/native-smoke.md)，各协议没有分别调参。只比较同一配置内的调度方法。[原表](../results/fabric.csv)与[区间](../results/effects/fabric.csv)
""",'small')


def against_ideal(ideal, costed, pair):
    """Charge only the treatment for the controller. Require matching packet inputs."""
    if (ideal.empty or not ideal[['control_ns','lag_ns','service_ns']].eq(0).all().all()
            or ideal['case'].nunique()!=1 or costed['case'].nunique()!=1):
        raise ValueError('expected one ideal and one cost scenario')
    paired=pd.concat([ideal[ideal.policy==pair[0]],costed[costed.policy==pair[1]]])
    return compare(paired.assign(case=0),pair)


def timing_page(book):
    d=study('timing')
    chunks=cases(d)
    ideal=chunks[0]
    rows=[]
    for x in chunks:
        v=x.iloc[0]
        costs='/'.join(f'{v[k]/1000:g}' for k in ['control_ns','lag_ns','service_ns'])
        wait=x[x.policy==B[1]].mean_control_ns.mean()/1e3
        vs0=lambda p:against_ideal(ideal,x,p)['gain_pct']
        rows.append([costs,f'{wait:,.1f}',percent(gain(x,CA)),percent(vs0(CA)),percent(gain(x,B)),percent(vs0(B))])
    z=study('primary').groupby('policy').mean(numeric_only=True)
    qps=.65*1600e9/8/MEAN_BYTES*128
    book.page('部署边界　/　控制器开销','把控制等待计入 FCT 后还有多少收益',f"""
64 端点，名义负载 0.65，字节和间隔同除 128。每次 1,024 条请求，六个种子。下表设置依次为 **发放 / 反馈 / 串行处理**，单位 μs，分别指决策完成到网卡发放的等待、完成通知延迟和单控制器处理耗时。

{grid(['三项设置','发放前耗时 μs','A 同成本','A 对零成本','B 同成本','B 对零成本'],rows)}

A 与链路计数比，B 与两阶段比。“同成本”对两种方法施加相同控制条件。“对零成本”只给新方案加入成本，对照沿用第一行。降幅都比较相同输入的平均 FCT。第二列为联合策略进入队列到发包的平均时间，包含排队、串行服务和发放等待。接纳时即登记资源，反馈滞后只延迟释放。

### 实现成本与可用预算

下表另用主组每次 1,536 条请求的本机测时。先取单次接纳的 P50 与 P95，再跨 12 个种子平均。计时不影响仿真事件。

{grid(['策略','P50 μs','P95 μs'],[[k,f"{z.loc[k,'schedule_p50_ns']/1000:.2f}",f"{z.loc[k,'schedule_p95_ns']/1000:.2f}"] for k in (CA[0],A[1],B[0],B[1])])}

缩放后的名义速率约为每秒 {qps:,.0f} 次，若每次服务 100 μs，单服务台名义利用率约 {percent(qps*100/1e4)}。本机测时含端口查找、登记与系统抢占，不含跨主机同步、释放和故障处理。原字节量组的到达率更低，不能直接套用这一预算。[控制压力数据](../results/timing.csv)
""",'dense')
