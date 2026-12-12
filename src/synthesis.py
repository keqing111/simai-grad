"""Cross-study results and replay instructions for the final report."""
from __future__ import annotations
from math import isfinite
import pandas as pd
from .evidence import expected
from .review import grid,percent,table
from .findings import study,gain,A,CA,B,CB,compare,change,by_size

CHAPTERS=(
    ('方向筛选','pilot_collectives pilot_incast pilot_stagger pilot_topology solo pilot_ark'),
    ('论文复现与释放规则','paper release16 releasefull'),
    ('开发与主实验','discover refine primary'),
    ('强基线、干预与修正','neighbors probe step fair factorial'),
    ('负载、网络与控制','load shape choices fabric timing'),
    ('拓扑扩展','scale scale2k'),
    ('原字节与配对缩放','unscaled16 unscaled64 largefull match16 match64 match1024'),
    ('公开轨迹与混合业务','natural timestamp mixedcache mixed'))


def totals(index):
    plan=expected()
    if (index.group.duplicated().any() or dict(zip(index.group,index.trials))!=plan
            or sorted(n for _,s in CHAPTERS for n in s.split())!=sorted(plan)):
        raise ValueError('incomplete report evidence')
    parts=[]
    for label,names in CHAPTERS:
        d=index[index.group.isin(names.split())]
        parts.append(dict(name=label,trials=int(d.trials.sum()),requests=int(d.requests.sum()),
                          bytes=int(d.network_bytes.sum()),observed=int(d.observed.sum())))
    return parts


def direction(low,high):
    if low>high or not isfinite(low+high):raise ValueError('bad limits')
    if low>0:return '区间高于零，支持同方向的互补效应'
    if high<0:return '区间低于零，独立组没有复现主组的方向'
    return '区间跨过零，证据不足以确定交互方向'


def us(value):
    return f'{round(value,2) or 0:.2f}'.replace('-','−')


def combination(book,primary,main,rep):
    stats=main[main.metric=='mean_us'].set_index('contrast',verify_integrity=True)
    f=rep[rep.metric=='mean_us']
    hold=f.set_index(['choices','contrast'],verify_integrity=True)
    keys={'joint_at_rescap','joint_at_social','interaction_rescap_social'}
    if set(hold.index)!={(k,j) for k in (1,2,4,8) for j in keys} or not (f.pairs==8).all():
        raise ValueError('incomplete holdout')
    mean=primary.groupby('policy').mean_us.mean()
    def estimate(r):
        return us(r.saving_us)+' ['+us(r.ci_low)+', '+us(r.ci_high)+']'
    rows=[]
    for score in ('count','rescap','social'):
        r=stats.loc['joint_at_'+score]
        rows.append([score,*[us(mean[x+score]) for x in ('','rack+','joint+')],estimate(r)])
    controls=[]
    for k in (1,2,4,8):
        t=hold.loc[k]
        r=t.loc['interaction_rescap_social']
        controls.append([k,us(t.loc['joint_at_rescap'].saving_us),us(t.loc['joint_at_social'].saving_us),
                         estimate(r),str(int(r.wins))+'/8'])
    key=stats.loc['interaction_count_social']
    part=stats.loc['interaction_rescap_social']
    four=hold.loc[4,'interaction_rescap_social']
    book.page('组合归因　/　同种子差分','更细的评分能否提高联合选择的价值',f"""
在同一种评分下，从分步选择换成联合搜索，平均 FCT 节省多少？记这项差值为 D。用两种评分的 D 做第二次相减，可估计组合的交互。下表单位均为 μs，括号内为种子配对 95% 区间。

### 先做事后分解，重用主组的 12 个种子

{grid(['评分','固定端','分步','联合','D 与区间'],rows)}

从 count 换成 social，联合搜索的额外节省为 **{estimate(key)} μs**。每次去掉一个种子，结果在 {us(key.loo_min)} 至 {us(key.loo_max)} μs 之间。单看从 rescap 到 social 这一步，额外节省为 **{estimate(part)} μs**。

从 rack+count 到 joint+social 总共节省 {us(stats.loc['switch_both'].saving_us)} μs。先换评分和先换选择顺序各占一半权重时，评分分摊 {us(stats.loc['order_average_cost'].saving_us)} μs，选择分摊 {us(stats.loc['order_average_joint'].saving_us)} μs。交互已包含在总量中。

### 再用独立的 8 个种子检验后一项

{grid(['候选数','D 余量','D 四段','四段减余量及区间','正差'],controls)}

按[事前写下的复验规则](../docs/interaction.md)，看四候选的平均交互。点估计为 **{us(four.saving_us)} μs**，{direction(four.ci_low,four.ci_high)}。各候选数量共用八个种子。该组每次 1,024 条请求，缺少 rack+count，无法独立检验换掉计数的完整交互。

单候选时，分步和联合的 social 应逐流相同。rescap 的联合实现还会把接收网卡纳入瓶颈项，所以两者的 D 未必同时为零。交互反映整条策略链的变化。单独看旧流代价还须参照 joint+self。

[主组交互表](../results/interaction.csv) · [候选数量复验](../results/interaction_choices.csv)
""",'dense')


def opening(book,index):
    count=sum(x['trials'] for x in totals(index))
    d=study('primary')
    short=by_size(table('distribution/primary'),*CA)['short']['gain']
    def result(pair):
        r=compare(d,pair)
        return [percent(r['gain_pct'],2),f"{percent(r['ci95_low'],2)} 至 {percent(r['ci95_high'],2)}",
                str(r['wins'])+'/'+str(r['pairs'])]
    rows=[[name,*result(pair)] for name,pair in
          [('固定端，对随机空闲预留',A),('固定端，对逐链路计数',CA),('联合选择，对分步选择',B)]]
    book.page('硕士毕业设计　/　数据中心网络与大模型推理','面向分离式推理的跨机架 KV 缓存传输协同调度',f"""
**摘要**　将预填充和解码分开部署后，多个请求的键值缓存会竞争相同的交换机出口和接收网卡。所有可用路径都忙时，空闲预留无法区分竞争强弱。即使某张网卡正好空闲，通向它的路径也可能拥塞。

本文用接纳与完成事件估计在途需求，按新请求的大小截断各条旧流的影响，先解决固定接收端的选路问题。再将候选接收端和路径一起比较，把新请求对同一条旧流的多段影响合并计价。

### 主实验结果

{grid(['比较','平均耗时降幅','95% 配对区间','胜出'],rows)}

64 端点，名义负载 0.65。请求大小和到达间隔同除 128。相对逐链路计数，固定端方法使短请求平均耗时{change(short)}。联合选择的对照拥有同样四个接收端，使用同样的路径评分。

> **研究闭环**　从论文复现、差异定位、组合与消融，到反例修正和独立复验，共 {count:,} 次 SimAI 包级仿真。结果衡量网络阶段，无法直接推出首 token 时延或 GPU 吞吐率。

[研究仓库](https://github.com/keqing111/simai-grad/tree/research/simai-lab)　·　[数据索引](../results/index.csv)　·　[交互图表](../reports/explorer.html)
""",'cover')


def archive(book,index):
    rows=[[r['name'],f"{r['trials']:,}",f"{r['requests']:,}",f"{r['bytes']/1e12:,.3f}",
           f"{r['observed']:,}"] for r in totals(index)]
    rows.append(['**合计**',f'{index.trials.sum():,}',f'{index.requests.sum():,}',
                 f'{index.network_bytes.sum()/1e12:,.3f}',f'{index.observed.sum():,}'])
    book.page('可复现性　/　核对范围','从汇总数字回到一次真实的仿真',f"""
{grid(['分组','次数','传输条数','载荷 TB','出口核对条数'],rows)}

仿真次数包括重复对照、不同策略和校准。字节数按有效载荷累计，1 TB 为 10¹² 字节。训练集合通信按每条队列对（QP）计数。这些合计量描述核对覆盖面，不能代替独立样本量。

1,024 端点原字节组和 2,048 端点缩放组均有逐流 QP 核验。前者未附加逐包出口观察器。出口统计仅包括挂载观察器且实际跨叶的流。PFC 为空也会核对文件摘要，单独匹配空文件不能证明路径相同。

### 三种复查深度

下载[研究分支](https://github.com/keqing111/simai-grad/tree/research/simai-lab)并按[环境说明](../README.md)安装依赖。第一条仅需 Python 和汇总表。后两条需构建 SimAI。

~~~bash
python3 -m src.closure --check
python3 -m src.closure --sample 3101
python3 -m tools.reproduce full --workers 4
~~~

第一条核对摘要与配对统计。第二条重新仿真五个策略，用单个种子核对输入、端口、完成记录和效果。第三条在独立目录全量重跑并比较逐次摘要，耗时可达数天。只需预实验时将 full 换成 pilots。

[逐组清单](../results/index.csv) · [摘要规则](../docs/receipts.md) · [实验表校验和](../results/SHA256SUMS) · [完整复现入口](../tools/reproduce.py)
""",'dense')
