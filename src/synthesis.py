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
每行按评分名称分组，用分步方案的平均 FCT 减去联合方案的平均 FCT，记作 D。两行 D 之差衡量整套规则的交互。下表单位均为 μs，括号内为种子配对 95% 区间。

### 先做事后分解，重用主组的 12 个种子

{grid(['评分','固定端','分步','联合','D 与区间'],rows)}

从 count 换成 social，D 增加 **{estimate(key)} μs**。每次去掉一个种子，结果在 {us(key.loo_min)} 至 {us(key.loo_max)} μs 之间。从 rescap 换成 social，D 增加 **{estimate(part)} μs**。

从 rack+count 到 joint+social 总共节省 {us(stats.loc['switch_both'].saving_us)} μs。先换评分和先换选择顺序各占一半权重时，评分分摊 {us(stats.loc['order_average_cost'].saving_us)} μs，选择分摊 {us(stats.loc['order_average_joint'].saving_us)} μs。交互已包含在总量中。

### 再用独立的 8 个种子检验后一项

{grid(['候选数','D 余量','D 四段','四段减余量及区间','正差'],controls)}

按[事前写下的复验规则](../docs/interaction.md)，看四候选的平均交互。点估计为 **{us(four.saving_us)} μs**，{direction(four.ci_low,four.ci_high)}。各候选数量共用八个种子。该组每次 1,024 条请求，缺少 rack+count，无法独立检验换掉计数的完整交互。

count 和 rescap 的联合实现都额外把接收网卡纳入瓶颈项，单候选时 D 也可能非零。social 在两种方案中都评价四段，单候选时应逐流相同。下一页固定四段评分范围，分别检验进度估计和旧流影响。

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

> **研究闭环**　从论文复现、差异定位、组合与消融，到反例修正和独立复验，共 {count:,} 次 SimAI 包级仿真，另做 24 次前缀并列对照。结果衡量网络阶段，无法直接推出首 token 时延或 GPU 吞吐率。

[研究仓库](https://github.com/keqing111/simai-grad/tree/research/simai-lab)　·　[数据索引](../results/index.csv)　·　[交互图表](../reports/explorer.html)
""",'cover')


def transfer_row(label,d):
    """Keep the two policies and the nominal load fixed across studies."""
    if (d.empty or not d.choices.eq(4).all() or not d.load.eq(.65).all()
            or d[['hosts','n','scale']].drop_duplicates().shape[0]!=1):
        raise ValueError('expected one four-receiver study at 0.65')
    g=compare(d,B)
    if g['pairs']<2:
        raise ValueError('no replication')
    settings=d.iloc[0]
    return [label,f'{int(settings.hosts):,}',f'{int(settings.n):,}',
            '原量' if settings.scale==1 else f'1/{int(settings.scale)}',
            f"{g['wins']}/{g['pairs']}",percent(g['gain_pct'],2),
            f"{percent(g['ci95_low'],2)} 至 {percent(g['ci95_high'],2)}"]


def conclusion(book):
    from .regimes import against_ideal
    blocks=[('主组',study('primary')), ('四段复验',study('factorial').query('choices==4')),
            ('原量复验',study('unscaled64')), ('原量短窗',study('largefull')),
            ('扩展拓扑',study('scale2k'))]
    stats=[transfer_row(name,d) for name,d in blocks]
    busy=study('load').query('load==1.10')
    timing=study('timing')
    ideal=timing.query('control_ns==0 and lag_ns==0 and service_ns==0')
    delayed=timing.query('control_ns==100000 and lag_ns==100000 and service_ns==100000')
    charged=against_ideal(ideal,delayed,B)
    wait=delayed.loc[delayed.policy==B[1],'mean_control_ns'].mean()/1000
    book.page('研究结论　/　适用条件','哪些收益值得保留，哪些条件会改变选择',f"""
### 有多个可行解码端，优先检验联合选择

保持四个候选、相同的路径评分和 0.65 的名义负载，比较先选端再选路与同时选择两者。下表给出联合方案相对分步方案的平均 FCT 降幅和种子配对区间。每行单独计算，端点数、请求数和缩放比例不能互相替代。

{grid(['组别','端点','请求/次','字节与间隔','胜出','降幅','95% 区间'],stats)}

单候选时两个方法做出相同选择。候选数量由服务端约束决定。公开数据中缺少真实预填充完成时刻，原时间窗口内打散同一时刻的请求后，链路争用和联合收益几乎消失。可行候选和竞争都影响收益。

### 简单计数仍是必要对照

固定接收端时，主组按剩余需求选路对随机空闲预留{change(gain(blocks[0][1],A))}，对逐链路计数{change(gain(blocks[0][1],CA))}，同时损失了短请求的平均性能。能同时换端和改路时，名义负载 1.10 下的联合方案对分步选择{change(gain(busy,B))}，对同样可联合选择的计数法{change(gain(busy,CB))}。过载组只评价有限窗口。

### 计入控制等待后，结论是否改变

发放、反馈和串行处理各 100 μs 时，联合选择平均等到发包需 {us(wait)} μs。与承受同样开销的分步方案相比，平均 FCT {change(gain(delayed,B))}。若分步对照无需等待，联合方案相对它的平均 FCT {change(charged['gain_pct'])}。因此部署评估需要把控制路径也计入完成时间。

这些结论只覆盖网络传输。前缀命中、显存限制和接收端计算队列需用实际服务数据校准，无法由网络节省直接推出首 token 加速。
""",'dense')


def archive(book,index):
    rows=[[r['name'],f"{r['trials']:,}",f"{r['requests']:,}",f"{r['bytes']/1e12:,.3f}",
           f"{r['observed']:,}"] for r in totals(index)]
    rows.append(['**合计**',f'{index.trials.sum():,}',f'{index.requests.sum():,}',
                 f'{index.network_bytes.sum()/1e12:,.3f}',f'{index.observed.sum():,}'])
    book.page('可复现性　/　核对范围','从汇总数字回到一次真实的仿真',f"""
{grid(['分组','次数','传输条数','载荷 TB','出口核对条数'],rows)}

仿真次数包括重复对照、不同策略和校准，另列 [24 次前缀并列对照](../results/cache_ties.csv)。字节数按有效载荷累计，1 TB 为 10¹² 字节。训练集合通信按每条队列对（QP）计数。合计量不能代替独立样本量。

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


def replication_gap(book,df=None):
    if df is None:
        from .timeline import verify_ark
        df=verify_ark()
    rows=[]
    for _,r in df.iterrows():
        rows.append([int(r.qps),percent(r.published_mean),percent(r['mean'],2),us(r.gap_mean_pp),
                     percent(r.published_p95),percent(r.p95,2),us(r.gap_p95_pp)])
    avg=df.gap_mean_pp.abs().mean()
    tail=df.gap_p95_pp.abs().mean()
    artifact=df[df.qps==30].iloc[0]
    book.page('复现评价　/　原文与仿真逐点核对','趋势、数值差距与论文图注的矛盾',f"""
[ARK 图 2 与第四节](https://arxiv.org/pdf/2610.41160#page=5)中的相对变化按下降为正统一符号。1 QPS 取正文，其余读图中标注。差值为本地降幅减去原文降幅，单位为百分点。负值表示本次收益较小。

{grid(['QPS','原文均值','本地均值','差值','原文 P95','本地 P95','差值'],rows)}

### 如何处理相互矛盾的原文信息

图注和正文把 25 QPS 称为改善最大的负载，图 2(a) 却把 20 QPS 的平均 FCT 降幅标为 **28.9%**，高于 25 QPS 的 **27.3%**。P95 的最大标值在 25 QPS，为 34.0%。这里保留图上数字，不根据文字重新排列点位。

### 差距如何解释

七个负载点的平均绝对偏差，平均 FCT 降幅为 **{us(avg)} 个百分点**，P95 降幅为 **{us(tail)} 个百分点**。七点共用同一批请求，以上为描述性汇总。一次接近不能验证整个模型，一次偏离也不足以归因于某个参数。

以本地样本平均载荷乘以 30 QPS，折算为四条 100 Gbit/s 上联总容量的 {percent(100*artifact.nominal_ratio,2)}。它是由目标到达率推得的名义比例。有限窗口内仍可排空，但不能当作稳定运行的瓶颈利用率。

原文使用 AstraSim 的 NS-3 后端。本地用 SimAI 的包级实现，选择 500 ns 传播时间、9,000 B 净荷和 DCQCN。随机数、拥塞反馈、预留释放和峰值采样都可能影响结果。通过后文的释放规则对照，只检验其中一项。

[对应数表](../results/paper_comparison.csv) · [复现设置](../docs/experiment_protocol.md)
""",'small')
