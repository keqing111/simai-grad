"""Generate the paired main findings from completed studies. Numbers come from raw result tables."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import pandas as pd
from .evaluate import load,contrast
from .review import table,improvement,percent,grid
from .graphics import intervals,curves

A=('ark_rand','rescap')
B=('rack+social','joint+social')
CA=('count','rescap')
CB=('joint+count','joint+social')
FIX=['ecmp','ark','ark_rand','ff','src','dst','p2c','count','work','cap','reswork','rescap','social']
FLEX=['jsq+ecmp','jsq+ark_rand','jsq+count','jsq+rescap','jsq+social',
      'rack+count','rack+rescap','rack+social','joint+count','joint+cap',
      'joint+rescap','joint+self','joint+repeat','joint+socialcap','joint+social']


@lru_cache(None)
def study(tag):
    return load(tag)


def compare(frame,pair,metric='mean_us',mixed=False):
    return contrast(frame,*pair,metric,allow_heterogeneous=mixed)


def gain(frame,pair,metric='mean_us',mixed=False):
    return compare(frame,pair,metric,mixed)['gain_pct']


def ci(r,level='95'):
    return percent(r[f'ci{level}_low'])+' 至 '+percent(r[f'ci{level}_high'])


def row_fig(label,effect):
    return label,effect['gain_pct'],effect['ci95_low'],effect['ci95_high']


def frame_table(df,policies,target,unit=1000):
    rows=[]
    for k in policies:
        m=df[df.policy==k]
        v=[m[f].mean()/unit for f in ('mean_us','p95_us','p99_us')]
        if not np.isfinite(v).all():raise ValueError(f'missing {k}')
        cells=[k,*[f'{x:.3f}' if unit==1000 else f'{x:.1f}' for x in v]]
        if k==target:cells=['**'+s+'**' for s in cells]+['目标']
        else:cells.append(percent(gain(df,(k,target))))
        rows.append(cells)
    return grid(['策略','平均','P95','P99','目标相对本行降幅'],rows)


def main_effects(book,d):
    effects=[compare(d,pair) for pair in [A,CA,B,CB]]
    a,x,b,y=effects
    numbers=[]
    for label,r in zip(('A 对空闲预留','A 对链路计数','B 对两阶段','B 对联合计数'),effects):
        numbers.append([label,f"{r['baseline_value']/1e3:.3f}",f"{r['new_value']/1e3:.3f}",
                        percent(r['gain_pct']),f"{r['wins']}/{r['pairs']}"])
    points=[row_fig(name,r) for name,r in zip(
             ['A 对随机空闲预留','A 对逐链路计数','B 对先选端再选路','B 对联合计数'],effects)]
    chart=book.figure('main-ci',intervals(points),
       '平均 FCT 降幅。横线为配对种子的 95% 重采样区间。竖线为零，右侧有利于新方法。')
    book.page('主要结果　/　配对种子','选路和联合选择分别带来多少改善',f"""
以下统一在 64 个网络端点、名义负载 0.65、四个候选和 1/128 字节规模下比较。每行的两个策略使用同一批请求，耗时列为平均 FCT，单位 ms。“胜出”按新方法在该种子上均值更低计算。

{grid(['比较','基准','新方法','平均降幅','胜出'],numbers)}

{chart}

### 两项预先指定的比较

**A，固定接收端。** 相对 ark_rand，平均下降 {percent(a['gain_pct'])}，P95 下降 {percent(gain(d,A,'p95_us'))}，P99 下降 {percent(gain(d,A,'p99_us'))}。平均降幅的 97.5% 区间为 {ci(a,'975')}。换用同样知道物理链路的 count 后，平均降幅为 {percent(x['gain_pct'])}。

**B，允许相同四个接收端。** 相对 rack+social，平均下降 {percent(b['gain_pct'])}，P95 下降 {percent(gain(d,B,'p95_us'))}，P99 下降 {percent(gain(d,B,'p99_us'))}。平均降幅的 97.5% 区间为 {ci(b,'975')}。相对 joint+count 的平均降幅为 {percent(y['gain_pct'])}。

两项主要比较的对照和选择权限不同，百分比不能相加。降幅是均值之比，某个请求仍可能更慢。见[主表](../results/primary.csv)与[配对结果](../results/effects/primary.csv)。
""",'small')


def ablations(book,d):
    if set(d.policy)!=set(FIX+FLEX):raise ValueError('incomplete main alternatives')
    z=d.groupby('policy').mean(numeric_only=True)
    dec=table('decisions/primary')
    c=dec.groupby('policy').sum(numeric_only=True)
    def share(k,col):return percent(100*c.loc[k,col]/c.loc[k,'n'])
    def g(k,target='rescap'):return percent(gain(d,(k,target)))
    book.page('消融分析　/　固定接收端','和简单计数相比，大小信息值多少',f"""
本页锁定第一候选，只允许改变路径。表内耗时均为 ms。最后一列为目标 rescap 的平均 FCT 相对本行策略的降幅。

{frame_table(d,FIX,'rescap')}

### 逐项替换规则

从最小编号预留 ark 换成随机空闲 ark_rand，平均降幅为 {g('ark','ark_rand')}。把源叶和目的叶的竞争一起考虑后，按流数选路的 count 相对 ark_rand 的平均降幅为 {g('ark_rand','count')}。这部分应与精细的剩余量估计分开归因。

相对按原始长度截断的 cap，加入进度估计的平均降幅为 **{g('cap')}**。相对按剩余量但不截断的 reswork，降幅为 **{g('reswork')}**。两项均为条件消融，不能当作相互独立的贡献。

### 当时有无未被使用的替代路径

这里的空闲仅指源叶上联和目的叶下联都没有在途流，不计两端网卡。存在空闲脊却选中忙脊的请求，ark_rand 占 {share('ark_rand','avoidable_fixed')}，rescap 占 {share('rescap','avoidable_fixed')}。rescap 仍有 {share('rescap','unavoidable_fixed')} 的请求在接纳时找不到空闲脊，需要进一步比较各路径的竞争程度。

src 和 dst 仅看一端，p2c 在两个脊间比较，ff 只接受两段均空闲的脊，找不到时随机回退。social 仍固定接收端，只把评分换成四段联合代价。见[状态重算](../results/decisions/primary.csv)。
""",'dense')
    book.page('消融分析　/　四个可行接收端','选择顺序和在途流代价的区别',f"""
各行有完全相同的候选集合。jsq 先按接收网卡计数选择，rack 还按机架总在途数破平，joint 同时搜索端点和路径。各列单位 ms，最后一列以 joint+social 为目标。

{frame_table(d,FLEX,'joint+social')}

### 是否需要把旧流计入

与只估计自身的 joint+self 相比，计入旧流后的平均降幅为 **{g('joint+self',B[1])}**。与逐链路重复计价的 joint+repeat 相比，按旧流 ID 去重的平均降幅为 **{g('joint+repeat',B[1])}**。与去掉时钟的 joint+socialcap 相比，使用进度估计的平均降幅为 {g('joint+socialcap',B[1])}。

### 接收端选择改变了什么

联合方案有 {share(B[1],'moved')} 的请求未用第一候选，{share(B[1],'rack_change')} 换了目的机架。遇到非空接收网卡的比例，两阶段为 {share(B[0],'rx_occupied')}，联合为 {share(B[1],'rx_occupied')}。各解码端接收总字节的变异系数为 {z.loc[B[0],'dst_cv']:.3f} 和 {z.loc[B[1],'dst_cv']:.3f}。

允许换端也改变了后续请求所见的网络状态。与固定接收端的 rescap 相比，组合方案平均降幅为 {g(A[1],B[1])}。这包含换端权限和评分规则两者的变化。仅用上一页的低编号预留作基准会混入更多因素。
""",'dense')


def by_size(df,base,new):
    d=df[(df.baseline==base)&(df.new==new)]
    result={}
    for name in ('short','medium','long','all'):
        part=d[d.band==name]
        n=int(part.n.sum())
        if not n:raise ValueError('empty size band')
        result[name]=dict(n=n,faster=100*part.faster.sum()/n,hurt10=100*part.hurt10.sum()/n,
            gain=improvement(part.mean_base_us.mean(),part.mean_new_us.mean()),
            slowdown=improvement(part.p99_slowdown_base.mean(),part.p99_slowdown_new.mean()))
    return result


def fairness(book):
    d=table('distribution/primary')
    rows=[]
    for label,comparison in [('A 对计数',CA),('B 对两阶段',B)]:
        bands=by_size(d,*comparison)
        for k,txt in zip(bands,('短','中','长','全部')):
            v=bands[k]
            rows.append([label,txt,f"{v['n']:,}",percent(v['gain']),percent(v['faster']),
                         percent(v['hurt10']),percent(v['slowdown'])])
    checks=table('decisions/primary')
    book.page('影响分布　/　请求级检查','平均值下降时，还有多少请求变慢',f"""
同一条输入在两个策略之间逐 ID 对齐，用固定的输入长度分层。短请求不超过 4,096 token，长请求超过 16,384 token，中间为中等请求。A 使用更强的链路计数对照。B 继续使用相同路径代价的两阶段对照。

{grid(['比较','长度','请求','均值降幅','更快占比','慢逾 10%','归一 P99 降幅'],rows)}

### 各列怎样计算

“更快占比”和“慢逾 10%”按请求计数，相等时不计入任一类。其他列先按种子算均值或分位数，再比较两侧跨种子均值。比较使用相同的输入长度与来源，B 允许按候选集合换接收端。两组的请求计数不可相加。

归一时间为单流 FCT 除以该净荷在 100 Gbit/s 网卡上的最短序列化时间。它保留了传播、确认与竞争的影响。长流的 FCT 会自然较长，而短流对固定开销相对敏感。该列可检查改善是否只体现在大流上。

### 用单独的实现核验调度

离线复核主组的 {len(checks)} 条运行时间线，共 {checks.n.sum():,} 个接纳状态。在有明确代价的策略中，重建并检查了 {checks.checked.sum():,} 次最小代价选择。逐流累加每段理想服务量，核对网卡、上下联在途数、选择的可行性和代价。允许同分时的不同破平方式。

> 请求级胜率描述分布。共享交换机的流有相关性，不能把这些请求数量当作独立样本数，也没有证明任意流都不会饥饿。[逐种子分层表](../results/distribution/primary.csv)
""",'small')


def change(g):
    if abs(g)<.01:return '变化不足 0.01%'
    return ('缩短 ' if g>0 else '延长 ')+percent(abs(g),2)


def primary_brief(base=None):
    from .document import Book
    from .supplement import probe_page
    b=Book(base) if base is not None else Book()
    d=study('primary')
    dist=table('distribution/primary')
    fixed,flex=[by_size(dist,*pair) for pair in (CA,B)]
    b.page('SimAI　/　固定条件下的主实验','跨机架 KV 传输的两项调度实验',f"""
在同一批待传输的键值缓存请求上，先看决定路径的方式，再看接收端和路径是否应该一起选。以下结果只针对 64 个端点、100 Gbit/s、名义负载 0.65 和理想控制。每种策略运行 12 个独立种子，每次 1,536 个请求。字节量和间隔同时缩小到 1/128。具体设置见[实验协议](../docs/experiment_protocol.md)。

### 哪部分对选题最有价值

**一　固定接收端。** 按链路在途流的已知大小与估计进度选路。相对随机空闲预留，平均完成时间{change(gain(d,A))}。若两种方法都能看到具体链路上的竞争，改用计数作为对照，平均完成时间{change(gain(d,CA))}。精细估计的边际贡献应按后一项讨论。

**二　允许四个接收端。** 把新流的预计瓶颈时间与它对已有流的预计延迟合并计价，一起搜索接收端和路径。同样的候选、同样的路径代价，联合选择相对先选端再选路，平均完成时间{change(gain(d,B))}。

### 请求越短，结论越需要区分

相对链路计数，固定端方法在长请求上{change(fixed['long']['gain'])}，短请求上却{change(fixed['short']['gain'])}。联合选择相对两阶段对照，在短请求上{change(flex['short']['gain'])}，长请求上{change(flex['long']['gain'])}。两组的可选动作不同，不能将两个百分比累加。

> 网络流完成时间从待传输到最后确认。未包含模型计算和生成过程。本页的结论需要结合原字节量、其他负载、近邻算法与共享网络实验解释。

[机制与公式](../docs/model.md) · [逐次核对表](../results/receipts/primary.csv) · [交互图表，下载后打开](../reports/explorer.html)
""",'cover')
    main_effects(b,d)
    ablations(b,d)
    fairness(b)
    probe_page(b)
    return b


if __name__=='__main__':
    primary_brief().save('primary')
