"""Additional mechanism checks and effects on other traffic."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .review import percent,grid,table
from .findings import study,gain,compare,ci,A,B,CA,CB
from .graphics import curves,intervals


def step_summary(f):
    if (f.empty or f.duplicated(['seed','window']).any()
        or (f.groupby('seed').window.nunique()!=4).any() or set(f.window)!=set(range(4))):
        raise ValueError('incomplete prefixes')
    means=f.groupby('seed').mean(numeric_only=True)
    def v(key):return means[key+'_saved_us'].mean()
    return dict(pairs=len(f),seeds=len(means),strict=f.strict.sum(),wins=int((f.total_saved_us>0).sum()),
                seed_wins=int((means.total_saved_us>0).sum()),own=v('own'),old=v('old'),
                overall=v('total'),forecast=v('forecast'),self_wins=int((f.own_saved_us>0).sum()),
                trade=int(((f.own_saved_us>0)&(f.total_saved_us<0)).sum()),
                receiver=f.receiver_changed.sum(),route=f.route_changed.sum())


def step_page(book,df=None):
    if df is None:df=table('step_deltas')
    a,b=[step_summary(df[df.history==h]) for h in ('count','rack+social')]
    cols=[]
    for label,k in [('实际节省 · 新流自身','own'),('实际节省 · 此前所有流合计','old'),
                    ('实际节省 · 合计','overall'),('决策时预测节省','forecast')]:
        cols.append([label,*[f"{x[k]:+,.2f}".replace('-','−') for x in (a,b)]])
    for label,k in [('预测严格占优的时刻','strict'),('新流更快的时刻','self_wins'),
                    ('整体累计时间更短的时刻','wins'),('新流更快但整体更慢的时刻','trade')]:
        cols.append([label,*[f"{x[k]}/{x['pairs']}" for x in (a,b)]])
    cols.append(['四次平均合计节省为正的种子',*[f"{x['seed_wins']}/{x['seeds']}"for x in (a,b)]])
    book.page('补充检验　/　单次决策','单独改一次选择，谁获得了时间',f"""
整套策略比较时，前期选择会改变后续的网络状态。这里把两次运行的路径、端点、到达与端口保持一致，直到最后一个请求才更换选择规则。之后不再注入请求，等待现有传输完成。

路径组将 count 的最后一次决策换成 rescap。联合组把 rack+social 的最后一次决策换成 joint+social。每个种子选 4 个时刻，共 192 次回放，构成 96 对。

{grid(['观察项，节省按 μs 计','路径组','联合组'],cols)}

### 如何解释差分

以最后一个请求到达为共同零点，旧流的剩余完成时间只计算此前尚未完成的部分。正数表示节省，负数表示新增等待。比较新旧两次运行所有流的完成时间之和，已经付出的成本相互抵消。路径组的预测仅针对新流，联合组的预测针对新旧流合计。

### 为什么不能把这张表当作平均收益

每条历史按到达顺序分成 4 段。每段从中点起找第一个新规则预期节省超过 1 ns 的请求，找不到则保留段尾。筛选只依据决策时刻能见的信息，有意偏向两种规则给出不同选择的时刻。联合组实际改变了 {int(b['receiver'])} 次接收端和 {int(b['route'])} 次脊选择，两者可以同时改变。

同一随机种子的四段有共同前缀。这是机制解释，正式平均收益仍看连续到达的主组。详见[单次干预协议](../docs/step.md)和[差分记录](../results/step_deltas.csv)。
""",'small')


def probe_page(book,df=None):
    if df is None:df=table('probe')
    rows=[]
    cases=['0.10','0.35','0.65','0.80','0.95','1.10','热点','同步突发']
    grouped=df.groupby(['case','policy']).mean(numeric_only=True)
    for i,label in enumerate(cases):
        x,y=[grouped.loc[(i,k)] for k in (A[1],B[1])]
        cells=[label]
        for row in [x,y]:
            cells.extend(percent(100*row[k]) for k in ('shared_capped_err_frac','shared_no_progress_err_frac'))
        rows.append(cells)
    main=grouped.loc[(2,A[1])]
    book.page('补充检验　/　进度估计','只观察接纳和完成，剩余量有多准',f"""
每个新请求完成选择后，用单独编译的观测入口读取发送端已确认的字节量。参照值为登记字节减已确认字节，包含已发送但未确认的部分。这个量通常大于接收端真正还缺少的字节，不能当作接收端真值。主入口无法读取这种反馈。

### 在新流实际共享的资源上核对截断量

{grid(['条件','固定端 · 时钟','固定端 · 原长','联合 · 时钟','联合 · 原长'],rows)}

分子为所有相关观察的估计绝对误差之和，分母为参照量之和，越低越好。新流大小为 B，各项先按 B 截断。“时钟”使用估计进度，“原长”始终沿用旧流初始字节数。表内先按运行计算，再取 5 个种子的平均。观测组每次 768 个请求，独立于主组。

### 估计误差的方向

名义负载 0.65、固定端 rescap 下，对全部在途流直接比较未截断剩余量，时钟的相对绝对误差为 {percent(100*main.err_frac)}，始终使用初始大小为 {percent(100*main.static_err_frac)}。时钟的带符号相对偏差为 {percent(100*main.bias)}，估计触及 1 B 下限的比例为 {percent(100*main.floor_hit)}。

共 {int(df.observations.sum()):,} 个“到达时刻与旧流”的观察，其中 {int(df.shared.sum()):,} 个涉及共享资源，{int(df.multiple.sum()):,} 个共享多段。长流会被重复观测，不能用它们的数量计算独立置信区间。

> 估计更准未必改善候选排序。[确认反馈对照](../docs/neighbors.md)通过独立入口让调度器读取即时确认进度，检验额外信息对选择结果的影响。[进度观测数据](../results/probe.csv)
""",'small')


def neighbor_page(book):
    d=study('neighbors')
    rows=[]
    for label,base,tgt in [('固定目的','bwrh',A[1]),('固定目的','bwrhf',A[1]),
                           ('联合选择','joint+bwrh',B[1]),('联合选择','joint+bwrhf',B[1])]:
        for suffix in ('','_ack'):
            pair=base+suffix,tgt
            r=compare(d,pair)
            rows.append([label,base,('即时确认' if suffix else '同一时钟'),percent(r['gain_pct']),
                         ci(r),percent(gain(d,pair,'p95_us'))])
    v,w=[compare(d,(target+'_ack',target)) for target in (A[1],B[1])]
    book.page('补充检验　/　最接近的选路规则','换成已有的剩余量选路算法再比较',f"""
[BWR](https://arxiv.org/pdf/1908.09070#page=3)用竞争流剩余量估计最坏情形。BWRH 按每条旧流的最慢共享边计一次，BWRHF 逐边加和。第六节的 8 GB 示例复算为 36 秒、55.5 秒。本文只枚举双层 Clos 中所有合法的等跳路径，保留四段有向容量。

下表固定目的使用 rescap，联合选择使用 joint+social。降幅都是上述方法相对各行对照的结果。列“可用信息”仅指对照算法，新方法沿用普通服务时钟。

{grid(['范围','对照','可用信息','平均降幅','95% 区间','P95 降幅'],rows)}

### 单独给新策略更多进度信息会怎样

以读取即时确认的同一方法作对照，普通时钟下固定端策略的平均降幅为 {percent(v['gain_pct'])}，联合策略为 {percent(w['gain_pct'])}。如果数值为负，表示额外信息在此条件下有用。即时确认没有加入跨机器传递代价，不能当成可免费使用的生产接口。

### 适用边界

联合 BWR 是将原本固定目的的论文规则扩展到相同候选集合。按发送端确认或虚拟服务量估计剩余量，均存在误差。未复现广域网任意路径搜索和原始负载。该项在主协议后增加，复用 12 个相同种子。额外可执行文件上 24 次重复控制与主组的流、QP 和 PFC 日志逐字节一致。

见[算法对应关系](../docs/neighbors.md)和[各对照的原表](../results/neighbors.csv)。这些补测不增加主组的统计样本量。
""",'dense')


def mix_summary(f,pair):
    return {metric:gain(f,pair,metric) for metric in ('mean_us','p95_us','train_jct_us','train_max_us')}


def coexistence(book):
    data=table('mixed')
    paired=data[data.shift_ns==0]
    rows=[]
    feedback=[]
    for case,part in paired.groupby('case'):
        if case==0:continue
        j=int(part.jobs.iloc[0])
        visible='可见' if part.visibility.iloc[0]=='known' else '隐藏'
        for label,comparison in [('选路',A),('联合',B)]:
            r=mix_summary(part,comparison)
            rows.append([str(j),visible,label,*[percent(x) for x in r.values()]])
    for j in (1,2):
        x=paired[(paired.jobs==j)&(paired.policy==B[1])].copy()
        x['case']=0
        x['policy']=x.visibility
        feedback.append(mix_summary(x,('blind','known')))
    ctrl=data[data.shift_ns>0].groupby('jobs').train_jct_us.mean()/1e3
    no=paired[paired.jobs==0]
    book.page('外部负载　/　训练与推理共网','KV 传输加速是否拖慢了训练作业',f"""
每个机架分配 6 个推理端和 2 个训练端。两类流只共享网络。每个训练作业的 8 个参与者进行 96 轮 4 MiB AllReduce，使用递归折半与加倍的通信依赖，迭代另加 150 μs。训练端口与 ECMP 路径固定。KV 负载 0.55，768 条请求，四候选，按 1/128 缩放。

表内均为降幅。选路组用 rescap 对 ark_rand，联合组用 joint+social 对 rack+social。负的训练 JCT 降幅表示训练变慢。各组使用 6 个种子。

{grid(['作业数','背景状态','比较','KV 平均','KV P95','平均 JCT','最慢 JCT'],rows)}

### 背景流信息的价值

“隐藏”组有真实训练包，但控制器只能记录 KV 事件。“可见”组还能看到训练流的接纳和释放。只改变可见性时，联合方案在一个、两个作业下的 KV 平均降幅分别为 {percent(feedback[0]['mean_us'])}、{percent(feedback[1]['mean_us'])}，训练平均 JCT 降幅分别为 {percent(feedback[0]['train_jct_us'])}、{percent(feedback[1]['train_jct_us'])}。

### 隔离对照

没有训练背景时，选路组与联合组的 KV 平均降幅为 {percent(gain(no,A))} 和 {percent(gain(no,B))}。延后 KV 直到训练结束，单作业和双作业的训练平均 JCT 为 {ctrl.loc[1]:.2f}、{ctrl.loc[2]:.2f} ms。这里没有共享 GPU、训练计算时长或存储干扰，JCT 只对应所建模的迭代过程。

ECMP 控制在切换可见性时必须给出相同的完整 QP 日志。训练作业仍然会因真实拥塞改变下一阶段的启动时刻。详见[共网实验](../docs/diagnostics.md)与[结果](../results/mixed.csv)。
""",'dense')
