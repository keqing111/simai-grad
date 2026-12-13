"""Paired AllReduce checks in addition to the first independent experiment."""
from math import ceil,isfinite
import pandas as pd
from .graphics import Svg,TEAL,ORANGE,NAVY,WHITE,MUTED,INK
from .layout_audit import contrast
from .portfolios import OUT
from .review import grid
from .shards import RULE
from .shards_audit import TAGS,SIGNATURE,review,design
from .study import sha


def tile_chart():
    """Each cell is a physical rack at a particular same-class logical position."""
    g=Svg(278,'四个相同类别的逻辑位置中，前两个位置面对异向慢叶，后两个位置互为伙伴。')
    for k in (0,1):
        dx=500*k
        g.box(dx+3,2,491,274,'#f1f6f8',12)
        g.label(dx+24,39,['统一排列','分片等距换位'][k],INK,25,bold=True)
        for j in range(4):
            y=56+53*j
            g.label(dx+24,y+30,f'分片 {j}',MUTED,22)
            for p in range(4):
                x=dx+121+89*p
                g.box(x,y,78,42,ORANGE if p<2 else NAVY,7)
                g.label(x+39,y+29,'ABCD'[(p+k*j)%4],WHITE,23,'middle',True)
    return g.end()


def diagnostic(book,d):
    ctr=pd.read_csv(OUT/'portfolio_controls.csv')
    if len(ctr)!=48 or len(ctr.drop_duplicates(['count','seed']))!=48:raise ValueError('missing comparisons')
    def pct(x):return f'{x.mean():.2f}%'
    tab=grid(['慢叶','原序→择序','原序→仅换位','择序→组合','仅换位→组合','换位节省量之差'],
           [[c,*[pct(g[f'{k}_pct']) for k in ('plain_to_best','plain_to_lane_only',
                                               'best_to_auto','lane_only_to_auto')],
             f'{g.interaction_us.mean():+.2f} µs'] for c,g in ctr.groupby('count')])
    pair=[]
    for c,g in d.groupby('count'):
        line=[c]
        for x,y in [('plain','best'),('best','auto')]:
            r=contrast(g,x,y,'dense','dense')
            line+=[f"{r['gain']:.2f}%",f"{r['wins']}/{r['ties']}/{r['losses']}"]
        pair.append(line)
    fixed=grid(['慢叶','择序对原序','胜/平/负','换位对择序','胜/平/负'],pair)
    book.page('因果检查   /   配对消融与平局','是两个机制互补，还是一个替代了另一个',f"""
## 把两种换位规则放回同一基础排列

{tab}

前四列效果用每个种子的相对耗时降幅取均值。末列为统一择序后换位节省的微秒数，减去在原序上换位节省的微秒数。正值表示在择序后启用换位的价值更大。各行使用同样的 12 个独立布局种子。

半数慢叶时，只换位也有收益。择序已能消除全部异向配对，此时两种操作部分替代。全体慢叶时，只换位仅缩短 0.94%，先择序再换位带来的额外降幅为 5.48%。这一档中，固定每个逻辑位置的慢脊类别后仍有进一步优化的余地。

## 使用完全相同的 QP 数

{fixed}

这里所有映射按容量比例拆给四条路径，均为 5,632 个 QP。半数慢叶时择序、全部慢叶时换位分别保持了改善方向。区别于常驻 QP 资源，这里统计的是一次操作发出的 QP 传输条数。

## 随机搜索何时没有选择能力

全体慢叶时，12 个统一随机搜索布局中有 12 个、独立随机分片搜索中有 11 个的八个候选估值全相等。原算法按顺序使用第一个。下一组对照让随机方案也利用慢脊类别。详见[逐次复算](../docs/layout_controls.md)，包括 32 次重抽近邻平局顺序的影响。
""",'small')


def check_receipt(entry,group):
    observed=(len(group),len(group.drop_duplicates(SIGNATURE)),group.qps.sum(),group['bytes'].sum())
    if observed!=(entry.records,entry.unique,entry.qps,entry.net_bytes):
        raise ValueError('inconsistent record, signature, QP or byte totals')


def check_timing(d,measured):
    ids=['ranks','width','seed']
    full=d[d['count']==d.leaves]
    expected={(n,w,s,m) for n,w,s in full[ids].drop_duplicates().itertuples(index=False,name=None)
              for m in ('best','auto','one','eight')}
    actual=set(measured[ids+['mapping']].itertuples(index=False,name=None))
    if (not expected or len(measured)!=len(expected) or actual!=expected
            or not all(isfinite(x) and x>0 for x in measured.median_cpu_us)):
        raise ValueError('incomplete or invalid planning cost measurements')


def shard_data():
    files=pd.read_csv(OUT/'shards_receipts.csv')
    if list(files.tag)!=list(TAGS):raise ValueError('missing supplemental study')
    groups=[]
    tasks=[]
    for r in files.itertuples():
        file=OUT/f'shards_{r.tag}.csv'
        if r.sha!=sha(file):raise ValueError('shard data changed')
        groups.append(pd.read_csv(file,float_precision='round_trip'))
        check_receipt(r,groups[-1])
        tasks+=design(r.tag)
    d=pd.concat(groups,ignore_index=True)
    review(d,tasks)
    review(d[d.mapping=='oracle'],design('oracle'),plan=True)
    check_timing(d,pd.read_csv(OUT/'shards_cost.csv'))
    return d


def show(r):
    return (f"{r['gain']:.2f}% [{r['lo']:.2f}, {r['hi']:.2f}]").replace('-','−')


def strong(book,d):
    g=d[d.width==4]
    solver=pd.read_csv(OUT/'portfolio_oracle.csv',float_precision='round_trip')
    if (len(solver)!=16 or solver.proved.sum()!=16 or not (solver.lower_units==solver.upper_units).all()
        or (solver.auto_units==solver.upper_units).sum()!=15):raise ValueError('unverified optima')
    rows=[]
    for method,name in [('best','统一择序'),('one','同类随机一次'),('eight','同类随机八次'),('oracle','同类整数最优'),('auto','等距换位')]:
        a=g[g.mapping==method]
        effect=contrast(g,method,'auto',RULE,RULE)
        digit='—' if method=='auto' else show(effect)
        rows.append([name,int(a.switched.sum()),f'{a.span_us.mean():.2f}',digit,
                    '—' if method=='auto' else f"{effect['wins']}/{effect['ties']}/{effect['losses']}"])
    table=grid(['对照','启用','耗时 / µs','等距换位对该行的降幅','胜/平/负'],rows)
    case=g[g.seed==8613].set_index('mapping')
    us=case.span_us
    book.page('最优性核对   /   同类内独立排列','等距换位离同类内的最优分配有多远',f"""
新增 16 个全体降速布局。固定统一择序、第一分片和所有位置的类别。每一轮对每个慢脊类别，所有成员在某条健康上联的合计净荷固定。改变排列只能在成员间重新分配这些净荷。

## 一个不依赖求解器的下界

每个分片的消息在两条或三条健康路径中均分，流量按连续比例估计。一条上联的份额用一条消息的六分之一为单位表示，取 0、2、3。将一个类别在一条上联的总份额除以该类机架数并向上取整，得到该类最大负荷的下界。再按该轮所有类别和端口取最大值。

整数规划为每个机架选各类逻辑位置的使用次数。扣除固定的第一分片，剩余次数表的行列和均为 3，可拆成三份完整的二分图匹配。16 个布局中，求出的计划每轮均达到下界。**等距换位有 15 个布局达到相同的模型最优值**。种子 8613 第三个跨叶折半轮峰值为 12 单位，下界为 11。该种子五轮加权估值为 324，比最优值 320 高 1.25%。

## 再在 SimAI 中比较实际耗时

{table}

每个对照都可在估计无改善时退回统一择序。随机方式固定第一分片，在同类别内独立洗牌其他分片。整数方案从求解器返回的分配中恢复，未使用模拟时长选优。上表区间按种子配对估计。种子 8613 上，等距换位为 {us['auto']:.2f} 微秒，整数方案为 {us['oracle']:.2f} 微秒。上联模型最优性不保证包级耗时最优。

[证明和分配表](../docs/layout_oracle.md)　·　[补充对照协议](../docs/shards_protocol.md)　·　[配对结果](../results/diversity/shards_contrasts.csv)
""",'dense')


def width(book,d):
    data=d[d.width==8]
    rows=[]
    for (n,c),g in data.groupby(['ranks','count']):
        row=[n,c,int(g.seed.nunique())]
        for ref,method in [('plain','best'),('kitor','best'),('best','auto'),('eight','auto')]:
            e=contrast(g,ref,method,RULE,RULE)
            row.append(f"{e['gain']:.2f}%")
        rows.append(row)
    tab=grid(['端点','慢叶','布局','择序对原序','择序对近邻','换位对择序','换位对随机¹'],rows)
    measured=pd.read_csv(OUT/'shards_cost.csv')
    cpu=measured.groupby(['ranks','mapping']).median_cpu_us.median()
    times=[]
    for n in (128,256,1024):
        g=d[(d.ranks==n)&(d['count']==d.leaves)]
        baseline=contrast(g,'best','auto',RULE,RULE)
        diff=baseline['base_us']-baseline['target_us']
        extra=cpu[n,'auto']-cpu[n,'best']
        needed=str(max(1,ceil(extra/diff))) if diff>0 else '无正收益'
        times.append([n,*[f'{cpu[n,k]/1000:.2f}' for k in ('best','auto','eight')],f'{diff:.2f}',needed])
    cost=grid(['端点','统一 / ms','等距 / ms','随机八次 / ms','单次节省 / µs','估算轮数'],times)
    book.page('补充复验   /   每机架八个端点','增加叶内端点后还能否摊薄决策成本',f"""
将机架内端点数从 4 增至 8，保持四条上联与每端点 4 MiB 不变。跨叶之前先做三轮叶内折半，每个机架获得八份独立分片。相同类别的 m 个位置，对第 j 个分片采用 ⌊jm/8⌋ 的循环偏移。

{tab}

*¹ 允许八次同类别内随机洗牌择优，也可保留共享排列。表中均为配对耗时降幅。每行同时改变或固定的条件见[补充方案](../docs/shards_protocol.md)。1,024 端点有 128 个叶，四个种子的方向只能视为规模可行性证据。*

## 使用同一计划多少次才能抵消离线规划时间

{cost}

各行只看所有机架均降速的布局。每种算法先预热一次，再测 5 次 Python 线程 CPU 时间的中位数，最后取布局间中位数。耗时包括生成基础映射、构造候选、负荷评分与约束检查。单次节省为启用等距换位相对统一择序的仿真微秒数均值。估算轮数将两列规划中位数之差除以单次节省，向上取整。

本机同时运行其他实验，线程 CPU 时间不含等待调度的时间，仍受缓存和 CPU 频率影响。估算假定映射可复用、收益不变且规划完全串行。路径探测和下发成本未测，Python 计时单列。

[规划计时](../results/diversity/shards_cost.csv)　·　[八分片记录](../results/diversity/shards_width.csv)　·　[大规模记录](../results/diversity/shards_large.csv)
""",'small')


def peak_chart(means):
    """Seven columns share an absolute 0–8 scale. Saved time uses a separate row."""
    g=Svg(318,'每轮单个机架最多遇到几次异向交换，以及等距换位相对步长 1 的时间节省')
    g.label(10,33,'单分片 KiB',MUTED,21)
    g.label(10,274,'节省时间 µs',INK,21,bold=True)
    for i,(method,label,color) in enumerate([('best','统一择序',NAVY),('unit','步长 1',ORANGE),
                                            ('auto','等距换位',TEAL)]):
        g.label(10,81+63*i,label,color,23,bold=True)
    for bit in range(7):
        x=157+bit*120
        t=means.loc[3+bit]
        g.label(x+55,33,str(256>>bit),MUTED,22,'middle')
        for i,(key,color) in enumerate([('best',NAVY),('unit',ORANGE),('auto',TEAL)]):
            n=t['max_mixed',key]
            if not 0<=n<=8:raise ValueError('invalid peak')
            y=80+63*i
            g.label(x+55,y,f'{n:.2f}',color,22,'middle',True)
            g.box(x+5,y+10,100,9,'#e8eef1',3)
            if n:g.box(x+5,y+10,100*n/8,9,color,3)
        us=t['span_us','unit']-t['span_us','auto']
        g.label(x+55,274,f'{us:+.2f}'.replace('-','−'),TEAL if us>=0 else ORANGE,22,'middle',True)
    g.label(10,310,'条形长度代表单架异向分片数，满格为 8。末行取步长 1 耗时减去等距换位耗时。',MUTED,19)
    return g.end()


def holdout(book,data):
    from .shards_rounds import mean_rows
    from .shards_audit import SIGNATURE
    d,effects,stages=data
    labels={'kitor':'近邻','plain':'原序','best':'统一择序','unit':'步长 1','eight':'随机八选一','auto':'等距换位'}
    rows=[]
    for r in effects.to_dict('records'):
        rows.append([r['count'],labels[r['target']]+' 对 '+labels[r['base']],f"{r['base_us']:.2f}",
                     f"{r['target_us']:.2f}",show(r),f"{r['wins']}/{r['ties']}/{r['losses']}"])
    means=mean_rows(stages)
    chart=book.figure('holdout',peak_chart(means),
        '全部降速。先对每轮每个布局取单机架异向交换数的最大值，再对布局求平均。末行合并折半与对应的反向收集轮。')
    saving=means.span_us.unit-means.span_us.auto
    unit=effects.query("base=='unit' and target=='auto'").iloc[0]
    vs_plain=effects.query("base=='plain' and target=='auto'").iloc[0]
    vs_near=effects.query("base=='kitor' and target=='best'").iloc[0]
    if not abs(saving.sum()-(unit.base_us-unit.target_us))<1e-8:
        raise ValueError('unsummed stage difference')
    finding=('区间包含零，无法区分两种偏移规则' if unit.lo<=0<=unit.hi else
             '本组等距换位耗时更短' if unit.lo>0 else '本组步长 1 耗时更短')
    book.page('独立复验   /   1,024 端点','在 128 个机架上比较两种换位规则',f"""
在首批四个布局之后，[固定六项比较](../docs/shards_holdout.md)，另取 9101–9112 共 12 个布局。每架八个端点，每端点 4 MiB，受影响机架各有一条上联降至 25 Gbit/s。各组均按快路径等分并执行全局轮同步。

{grid(['慢叶','目标对基线','基线 µs','目标 µs','降幅 [95% 区间]','胜/平/负'],rows)}

降幅逐布局配对计算，区间由布局重采样得到。随机八选一也只在同一降速方向内换位。相对步长 1，{finding}。四分片与八分片实验还改变了机架数量和布局，无法将差异只归因于分片数。

**传输条数也有代价。** 半数降速时，统一择序比近邻少发 {vs_near.qp_gain:.2f}% 的 QP。全部降速时，等距换位比原序多发 {-vs_plain.qp_gain:.2f}%。这些是模拟传输次数，不代表网卡常驻的 QP 数。

### 从每一轮看，时间差出在哪里

{chart}

同类换位保持各轮异向交换总数和 QP 数。事后按轮分解，等距换位相对步长 1 在七对跨架轮合计节省 {saving.loc[3:].sum():.2f} µs，在三对架内轮节省 {saving.loc[:2].sum():.2f} µs。128 和 64 KiB 两档合计节省 {saving.loc[4:5].sum():.2f} µs。单架异向交换数反映负荷的集中程度，端口分布、排队与反馈也会改变耗时。

[84 次运行](../results/diversity/shards_holdout.csv)包含 {len(d.drop_duplicates(SIGNATURE))} 个不同输入，核对了 {d.qps.sum():,} 条 QP。[配对降幅](../results/diversity/shards_holdout_effects.csv) · [逐轮分解](../results/diversity/shards_holdout_rounds.csv)
""",'dense')


def advice(book,d,limits,wide):
    rows=[]
    for g,desc in [(limits[(limits['count']==32)&(limits.payload==s)&(limits.rate==r)&
                      (limits.service_ns==0)],label)
                   for s,r,label in [(65536,25,'64 KiB · 25 G'),(1048576,25,'1 MiB · 25 G'),
                                     (4194304,50,'4 MiB · 50 G')]]+[
                    (d[d['count']==32],'4 MiB · 25 G')]:
        x=contrast(g,'plain','auto','dense','dense')
        y=contrast(g,'plain','auto','dense',RULE)
        z=contrast(g,'plain','auto',RULE,RULE)
        rows.append([desc,x['n'],*[f"{q['gain']:.2f}%" for q in (z,x,y)]])
    tab=grid(['所有机架均降速','布局','等分→等分','比例→比例','比例→等分'],rows)
    def large(c,ref,t):
        v=wide[(wide.ranks==1024)&(wide['count']==c)]
        return contrast(v,ref,t,RULE,RULE)
    a=large(64,'kitor','best')
    b=large(128,'best','auto')
    book.page('结论   /   使用条件与证据边界','能够支持哪些策略判断',f"""
## 在研究范围内优先考虑哪一项

- **半数机架降速时先改通信伙伴。** 快路径均分下，128 端点的独立组比近邻适配节省 14.91%。最差配对有容量上界，按编号奇偶性放置可达到该上界。512 端点四组复验相对近邻缩短 14.51%。1,024 端点的 12 个新布局上，相同对照的降幅为 {show(a)}。
- **全部机架降速时再看换位。** 每叶 4 个端点，128、256、512 端点时换位相对共享排列分别缩短 5.48%、7.69%、7.15%。每叶 8 个端点时，256 端点下降 9.01%，1,024 端点的 12 个新布局上降幅为 {show(b)}。这些比较均为 4 MiB 输入及 25 Gbit/s 降速链路。
- **稀疏退化时保留原序候选。** 同向分组可能主动制造冲突。没有慢链路时，组合方案生成原序计划。仅 4 个慢叶时，它和统一随机择优未拉开差距。24 个慢叶时，额外换位出现小幅退化。

## 不能把换位收益当作停用所有慢链路的依据

{tab}

每列都比较原序和完整映射，箭头表示从原序的分流方式到完整映射的分流方式。等分指仅用快路径，比例指四条路径均用。保持等分，两种映射的差异往往很大。但若原序已经按容量比例分配，改用等分在 50 Gbit/s 时反而平均慢 2.18%。保留比例分配、只替换映射，仍快 4.13%。测试的 64 KiB 和 1 MiB 未显示对比例原序的稳定增益。

## 可主张的范围

[多树、分块换位和多通道已有先例](../docs/layout_related.md)。这里的贡献是针对特定递归交换图的配对规则、类内分片换位及可核对的估计下界。主表采用全局轮屏障。只等伙伴的补充比较仍假设静态拓扑、单次操作、等长归约和即时同步。未测并发作业、切换时的丢包恢复或真实设备训练速度。
""",'small')


def alternate(book):
    info=pd.read_csv(OUT/'swap_receipts.csv').iloc[0]
    if (info.plan_sha!=sha(OUT/'swap_plan.csv') or info.run_sha!=sha(OUT/'swap_runs.csv')
            or info.control_sha!=sha(OUT/'shards_control.csv')):raise ValueError('swap study changed')
    effects=pd.read_csv(OUT/'swap_contrasts.csv')
    rows=[]
    for kind,label in [('unit','同类步长 1'),('bits','轮换逻辑位'),('swap1','一步交换'),('swap8','最多八步交换')]:
        ref=effects[effects.target==kind].set_index('base')
        u=ref.loc['auto']
        rows.append([label,int(u.switched),f"{u.target_us:.2f}",show(u),
                     f"{int(u.wins)}/{int(u.ties)}/{int(u.losses)}",f"{ref.loc['best','gain']:.2f}%"])
    tab=grid(['替代方案','启用','耗时 / µs','对等距换位降幅','胜/平/负','对统一降幅'],rows)
    book.page('后置探索   /   另一种规则能否做到同样的事','步长为 1 的简单换位也有效',f"""
前面证明的是同类换位的潜力。为检验哪部分设计起作用，在同一批 16 个新布局上另做四种替换。统一排列仍由第一项机制决定，每种方法保留第一个分片，按同一个负荷估计决定是否接受变动。表中降幅为**该行相对于指定对照**，负数表示该行更慢。

{tab}

## 偏移公式没有稳定分出高下

同类步长 1 对第 j 个分片移动 j 个位置。它和等距换位各胜 8 次，差值区间包含零。把每个分片跨叶轮翻转的二进制位循环平移，收益较少。两者都可在一次候选评分后决定是否启用。种子 8613 的步长 1 也达到了同类估值下界，将 622.039 微秒降至 617.061 微秒。

## 为什么逐对交换停在第一步

从统一排列出发，三条可改动分片各有 496 种位置交换，允许交换不同慢脊类别。在 16 个布局中评估 23,808 个起步动作，均未严格降低预计代价。因此最多做八步的方案也没有走出第一步。

统一排列出现异向配对时，某个机架在两条健康上联各占 12 单位。只换一个分片，原先另三个分片已在这两条上联各占 9 单位。若新伙伴仍异向，两条可用上联与旧集合至少重合一条，该端口仍占 12 单位。一次交换还只能改变每轮最多两个伙伴对。必须同时改善所有并列瓶颈才可能加快该轮。

[逐轮证明和反例](../docs/layout_swap.md)仅适用于此初态的严格下降搜索。未排除允许平步、改变多个分片或跨类全局求解的改进。64 次新增仿真中，相对两项基线共增加 {int(info.new_unique)} 个不同输入。因布局复用，此页为机制分析，不增加独立样本数。
""",'small')


def planner_page(book):
    from .layout_planner import published
    primary,repeat=published()
    def full(rows):return [r for r in rows if r['count']*r['width']==r['ranks']]
    table=[]
    labels={'portfolio_confirm':'128 确认','shards_control':'128 补充'}
    for r in full(primary):
        table.append([labels.get(r['suite'],str(r['ranks'])),str(r['width']),
                      *[f"{r[k]:.2f}" for k in ('shared_us','full_us','mask_us','extra_us','sim_saved_us')],
                      f"{r['exceeds_planning']} / {r['layouts']}"])
    tab=grid(['端点','分片','统一','整数评分','按位判断','额外开销','通信节省','覆盖¹'],table)
    first,last=[next(r['extra_us'] for r in full(rows) if r['ranks']==1024) for rows in (primary,repeat)]
    book.page('实现与开销   /   只用快路径时的等价判定','如何判断换位能否严格降低最重端口负荷',f"""
上页的估算显示，若计划只用几轮，Python 实现的计算代价可能超过通信节省。下面对统一择序和换位使用相同的 C++ 实现，检查能否只判断峰值是否下降，省去完整的负荷累加。

## 只需检查哪些端口始终承担半份消息

令每机架分片数为 W，一份消息为 12 单位。4、3、2 条可用路径分别使每个可用端口分到 3、4、6 单位。全网健康时各轮峰值始终为 3W。若有慢叶但该轮没有异向对，每个慢叶固定使用三个快口，峰值恰为 4W。同类内换位不改变这两种情形。

有异向对时，统一排列的峰值为 6W。换位后每个端口最多承担 6W，只有某一物理机架的所有分片都在同一端口上分到 6 单位，才会达到等号。用四位数标记各分片上分到 6 的端口，逐机架按位求交。若该轮每个机架的交集都为空，峰值必降。其他轮不可能变差，可直接接受换位。

## 全部机架降速，单位为微秒

{tab}

*¹ 每个布局分别计算通信节省和额外规划开销，统计前者为正且大于后者的个数。各耗时列为布局间中位数。额外开销为按位判断耗时减统一择序耗时后再取中位数。整数方案为两次完整评分。*

重建 208 条策略记录的通信输入，摘要均与原 SimAI 输入相同。1,024 端点组两次额外开销分别为 {first:.2f} 和 {last:.2f} 微秒。两次均为预热后的单线程 CPU 计时，未计平局次序生成、故障发现、下发与同步。104 个布局条件中，48 个改变了输入，46 个通信更快，45 个的节省超过上述开销。

[等价性证明、计时噪声和反例](../docs/layout_planner.md)　·　[原生实现](../tools/layout_planner.cpp)　·　[测量表](../results/diversity/planner_times.csv)
""",'dense')
