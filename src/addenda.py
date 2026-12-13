"""Follow-up checks of the two most important interpretation risks."""
from math import isclose
from .findings import change,ci
from .review import table,grid,percent


def fair_record(df,case,pair,band,metric='mean_us'):
    row,=df[(df['case']==case)&(df.baseline==pair[0])&(df.new==pair[1])
            &(df.band==band)&(df.metric==metric)].to_dict('records')
    return row


def fair_page(book):
    d=table('fair_bands')
    rows=[]
    for i,load in enumerate(('0.65','0.90')):
        for name,pair in [('原方法对计数',('count','rescap')),('加权对计数',('count','fair')),
                          ('固定端只改权重',('social','fair')),('联合只改权重',('joint+social','joint+fair'))]:
            def value(band,metric='mean_us'):return percent(fair_record(d,i,pair,band,metric)['gain_pct'])
            rows.append([load,name,value('short'),value('long'),value('all'),
                         value('all','mean_slowdown'),value('all','p99_slowdown')])
    r=fair_record(d,0,('count','fair'),'short')
    s=fair_record(d,0,('count','fair'),'all')
    j=fair_record(d,0,('joint+social','joint+fair'),'short')
    book.page('后续检验　/　独立种子','按原始长度加权能否减轻短流损失',f"""
主组里，固定目的端按剩余量选路相对计数改善了长请求，却拖慢了短请求。于是另取 5401–5410 十个新种子，检查 0.65 和 0.90 两个负载。每次 1,024 条请求。完全保留主结果，这个新假设只在本页评价。

### 只改变既有流在评分中的权重

依据[按原始服务量的倒数计价](https://arxiv.org/pdf/1203.5040#page=4)的思想，让旧流 i 的预计延迟乘以 B / B_i。短旧流受同样的阻塞时会有更大权重。原始长度只用于权重，估计剩余量仍用于计算阻塞时长。一条旧流仍只计一次。所有候选有效字节相同。

{grid(['负载','比较','短流','长流','全部','归一均值','归一 P99'],rows)}

前三个结果列是平均 FCT 降幅。末两列是时长除以各自独占序列化下界后的降幅，全部请求参与。“原方法”用 rescap，“加权”用 fair。只改权重时从 social 换成 fair，其他动作与信息保持不变。

### 名义负载 0.65 的不确定性

相对计数，加权方法的短请求平均时间{change(r['gain_pct'])}，降幅的 95% 配对区间为 {ci(r)}。全部请求平均时间{change(s['gain_pct'])}，降幅区间为 {ci(s)}。允许四个候选时，联合方法只改变权重，短请求平均时间{change(j['gain_pct'])}，降幅区间为 {ci(j)}。

两个负载共享请求序列。负降幅表示恶化，样本不足以作长期公平性保证。应将保护短流、平均网络时间与最差归一延迟分开讨论。

[独立实验协议和算例](../docs/fair.md) · [全部分层对照](../results/fair_bands.csv)
""",'small')


def point(x):
    return f'{x:+.1f}'.replace('-','−') if abs(x)>=.05 else '0.0'


def shift_line(r):
    if not isclose(r['compressed']-r['full'],r['change'],abs_tol=1e-9):
        raise ValueError('wrong shift in points')
    label={'ark':'A 对 ARK','ark_rand':'A 对预留','count':'A 对计数',
           'rack+social':'B 对两阶段','joint+count':'B 对联合计数'}[r['baseline']]
    return [f"{r['hosts']:,}",label,percent(r['full']),percent(r['compressed']),point(r['change']),
            point(r['ci95_low'])+' 至 '+point(r['ci95_high']),f"{r['sign_flips']}/{r['pairs']}",
            f"{r['normalized_time']:.2f}"]


def fidelity_page(book):
    from .findings import study,compare,CA,B
    df=table('fidelity')
    d=df[df.metric=='mean_us']
    data=[shift_line(r) for r in d.to_dict('records')]
    changed=int((d.full*d.compressed<0).sum())
    peak=max(abs(d.change))
    tails=[compare(study(tag),pair,'p99_us') for tag in ('unscaled16','match16') for pair in (CA,B)]
    uncertain=sum(r['ci95_low']<=0<=r['ci95_high'] for r in tails)
    tail_change='，'.join(f"{label}从 {percent(tails[i]['gain_pct'],2)} 变为 {percent(tails[i+2]['gain_pct'],2)}"
                        for i,label in enumerate(('A 对计数','B 对两阶段')))
    book.page('有效性　/　逐条配对','缩放字节量会让收益变化多少',f"""
原字节量组各增加一份 1/128 的成对副本，共 90 次模拟。逐条核对 15 份输入中的 15,000 个请求。端点、四候选、顺序和算法均不变。所有载荷恰好除以 128，缩放时刻乘以 128 后与原时刻相差不超过 64 ns。两边都关闭逐包出口观察，保留 QP 日志。

### 以平均 FCT 为同一个终点

{grid(['端点','比较','原量','缩放','差值','95% 区间','翻转','耗时比'],data)}

### 读表

- **差值**是缩放降幅减去原量降幅，单位为百分点。正值说明缩放使该对照更有利于新方法。区间使用相同的种子重采样索引同时计算四个量。
- **翻转**是同一种子中方法优劣严格反转的次数，平局不计。分母为该规模使用的配对种子数。
- **耗时比**是新方法在缩放组的平均 FCT 乘以 128 后与原量 FCT 的比值。接近 1 表示时长近似同比缩短。

### 能否将缩放结果直接换算为原始收益

这 {len(data)} 行中，有 {changed} 行跨种子平均效果的方向翻转。平均降幅的最大偏差为 {peak:.2f} 个百分点。协议反馈周期、包头、传播时延和最大包长均未随载荷缩放，包数与拥塞反馈次数也会改变。不能把缩放作为无损加速。

16 端点的 P99 降幅中，{tail_change}。四个 95% 区间中有 {uncertain} 个包含零。每次固定 1,000 条请求，1/256 的规模组另计。见[缩放协议](../docs/diagnostics.md)与[配对表](../results/fidelity.csv)。
""",'dense')


def action_map(d):
    from .graphics import Svg,NAVY,TEAL,MUTED,WHITE,INK
    rows=d['options']
    if (len(rows)!=16 or [(x['candidate'],x['path']) for x in rows]!=[(i,k) for i in range(4) for k in range(4)]
        or not rows[d['base']]['control'] or not rows[d['chosen']]['minimum']):
        raise ValueError('not a paired four-by-four decision')
    g=Svg(345,'联合评分，单位微秒。蓝色原选择，绿色新选择')
    g.label(25,35,'接收端 / 代价',MUTED,20)
    for k in range(4):g.label(291+k*201,35,'脊 '+str(k),MUTED,22,'middle',True)
    for n,x in enumerate(rows):
        i,k=divmod(n,4)
        left,top=194+k*201,53+72*i
        if k==0:
            g.label(15,top+38,'D'+str(x['dst']),INK,22,bold=True)
            g.label(94,top+38,'叶 '+str(x['dst']//8),MUTED,19)
        base,chosen=n==d['base'],n==d['chosen']
        g.box(left,top,193,62,TEAL if chosen else NAVY if base else '#edf3f6',7)
        marker='新旧相同 ' if chosen and base else '新 ' if chosen else '原 ' if base else ''
        g.label(left+96,top+40,marker+f"{x['score_ns']/1000:,.1f}",WHITE if marker else INK,
                21 if chosen and base else 23,'middle',bool(marker))
    return g.end()


def decision_page(book):
    from .cases import assemble
    d=assemble()
    x,y=[next(r for r in d if r['seed']==3101 and r['case']==i) for i in (0,4)]
    figure=book.figure('choice',action_map(y),
       '联合组在接纳前计算的 16 个分数，单位 μs。蓝色是两阶段方法的原选择，绿色是联合方法的新选择。')
    m,n=[y['options'][y[k]] for k in ('base','chosen')]
    def route(item):
        return 'D'+str(item['dst'])+' 经脊 '+str(item['path'])
    def outcome(t):
        return ('增加 ' if t<0 else '减少 ' if t>0 else '变化 ')+f'{abs(t):,.2f} μs'
    book.page('单次干预　/　配对案例','决策时看到的代价与实际结果有多远',f"""
各取种子 3101 第一个时段的干预。两组拥有各自的共同历史。选择示例只按种子与时段排序，保留与估计方向不一致的情况。

### 联合组的第 {y['id']+1} 条请求

预填充端 P{y['src']} 有 {y['bytes']/1048576:.2f} MiB 数据待传，接纳前有 {y['alive']} 条传输尚未完成。表内所有格子统一用联合代价解释。原规则先选接收端，只能在这一行中找最小值。

{figure}

从 {route(m)} 换到 {route(n)}，自身瓶颈估计从 {m['own_ns']/1000:.2f} 降到 {n['own_ns']/1000:.2f} μs，旧流影响估计分别为 {m['external_ns']/1000:.2f} 和 {n['external_ns']/1000:.2f} μs。两次包级重放测得新流时间{outcome(y['own'])}，旧流合计{outcome(y['old'])}，总体{outcome(y['total'])}。

### 选路组的第 {x['id']+1} 条请求

固定接收端，在 {x['alive']} 条流尚未完成时，将最后一条流从脊 {x['options'][x['base']]['path']} 转到脊 {x['options'][x['chosen']]['path']}。新规则预计自身节省 {x['forecast']:.2f} μs，实际自身时间{outcome(x['own'])}，旧流等待合计{outcome(x['old'])}。单链路等权共享的近似可能排错顺序。

估计来自接纳前的状态，实际结果来自原动作与新动作两个对照。其余候选只计算分数。[查看所有候选评分](../results/alternatives.csv) · [离线交互回放](../reports/decisions.html)
""",'small')


def release_lines(d,scale):
    from .findings import gain
    unit=1000 if scale=='原量' else 1
    out=[]
    for title,method in [('持有者','ark'),('字面清除','ark_literal'),('实际占用','ark_live')]:
        x=d[d.policy==method]
        out.append([scale,title,f'{x.mean_us.mean()/unit:,.2f}',percent(gain(d,('ecmp',method))),
                    percent(gain(d,('ecmp',method),'p95_us')),percent(100*x.fallback_count.sum()/x.n.sum())])
    return out


def release_page(book):
    from .release import combined,full_decisions
    from .findings import study,compare
    f=combined()
    g=study('release16')
    d=full_decisions(f).set_index('policy',verify_integrity=True)
    owner,raw,active=d.loc['ark'],d.loc['ark_literal'],d.loc['ark_live']
    from .fidelity import gap
    matched=gap(f,g[g.seed.isin(f.seed)],('ark','ark_literal'))
    rows=release_lines(f,'原量')+release_lines(g,'1/128')
    a,b=[compare(g,('ark',variant)) for variant in ('ark_literal','ark_live')]
    book.page('复现敏感性　/　预留表释放','若回退流先完成，谁能清空预留',f"""
[ARK 算法 1](https://arxiv.org/pdf/2610.41160#page=4)只在选到空位时登记预留。第 27 行对完成事件直接执行删除，没展开多流共享脊时的处理。为核对这点，另写了两种规则，与原来只允许表内持有者清除的版本比较。

**字面清除**按第 27 行操作，任何流完成都会删掉路径记录。**实际占用**记录每个脊上的所有在途流，最后一条完成时才重新开放，属于额外对照。每种实现都选择最小空闲编号。满时用同一条请求对应的随机数回退。

### 双叶四脊的配对实验

每次 1,000 条请求，降幅均相对同组 ECMP。原量组为 25 QPS，耗时用 ms。缩放组将字节和到达间隔同除 128，模拟时钟下为 3,200 QPS，耗时用 μs。缩放组的六个种子包括原量组唯一的种子。

{grid(['载荷','释放规则','平均耗时','平均降幅','P95 降幅','回退比例'],rows)}

### 控制表的空闲与真实占用

原量组中，[持有者规则](../results/decisions/unscaled16.csv)选中繁忙脊 {int(owner.busy)} 次，扣除 {int(owner.fallback)} 次全忙回退，有 {int(owner.assigned_busy)} 次获得预留时路径仍有传输，其中 {int(owner.avoidable)} 次有其他空闲脊可选。[字面清除](../results/decisions/releasefull.csv)有 {int(raw.assigned_busy)} 次获得预留时路径未空，末次接纳前有 {int(raw.unowned_release)} 个完成事件清除了其他流的记录。按实际占用判断时，仍忙却成功预留的次数为 {int(active.assigned_busy)}。

相对持有者规则，六个缩放种子中字面清除的平均降幅为 {percent(a['gain_pct'])}，95% 区间为 {ci(a)}。按实际占用的对应数字为 {percent(b['gain_pct'])}，区间为 {ci(b)}。

只比较同一个种子，字面清除相对持有者的平均降幅，原量为 **{percent(matched['full'],2)}**，缩放后为 **{percent(matched['compressed'],2)}**。原量只有一个种子。该事后检验不能反推作者的实现，原复现口径保持不变。[伪代码与对照](../docs/ark-release.md)
""",'small')


def budget(d,policy,mean_bytes=None):
    from .fabric import MEAN_BYTES
    keys=['hosts','per_leaf','spines','trunk','load','qps','scale']
    if d.empty or not d[keys].nunique().eq(1).all():raise ValueError('mixed scenarios')
    x=d[d.policy==policy]
    if x.empty:raise ValueError('missing decision cost')
    r=x.iloc[0]
    if r.qps or r.load<=0:raise ValueError('expected nominal load')
    capacity=int(r.hosts/(2*r.per_leaf)*r.spines*r.trunk)
    full_gap=8*(MEAN_BYTES if mean_bytes is None else mean_bytes)/r.load/capacity/1000
    scaled=full_gap/r.scale
    mean=x.schedule_mean_ns.mean()/1000
    return dict(hosts=int(r.hosts),capacity_gbps=capacity,full_gap_us=full_gap,sim_gap_us=scaled,
        policy=policy,mean_us=mean,median_us=x.schedule_p50_ns.mean()/1000,p95_us=x.schedule_p95_ns.mean()/1000,
        sim_ratio=mean/scaled,full_ratio=mean/full_gap)


def controller_page(book):
    from .findings import study
    from .regimes import cases
    blocks=[*cases(study('scale')),study('scale2k')]
    rows=[]
    for x in blocks:
        a,s,b=[budget(x,k) for k in ('rescap','rack+social','joint+social')]
        rows.append([f"{a['hosts']:,}",f"{a['sim_gap_us']:,.2f}",f"{a['full_gap_us']:,.1f}",
                     *[f"{r['mean_us']:.1f}" for r in [a,s,b]],f"{b['sim_ratio']:.2f}"])
    r=budget(study('largefull'),'joint+social')
    book.page('部署边界　/　串行决策预算','千端点拓扑能跑通，控制器能跟上吗',f"""
模拟时间和本机经过时间是两套时钟。理想组允许控制器在同一模拟时刻完成多次选择。若采用一个串行决策线程，平均服务时间需低于平均到达间隔才能避免长期积压。以下计算只作数量级检查，没有把宿主机抢占写进网络仿真。

### 名义平均到达间隔与本地决策开销，单位 μs

原尺寸间隔按 8 × 平均请求字节数 /（0.65 × 所有源叶上联容量）换算。规模组将此间隔与载荷都除以 256。选路、两阶段、联合三列为计时器记录的每次决策经过时间，先在每次运行内平均，再跨种子平均。

{grid(['端点','缩放间隔','原量间隔','选路','两阶段','联合','联合 / 缩放间隔'],rows)}

### 大规模解释中的两个限制

**缩放会放大每秒决策次数。** 在 2,048 端点下，联合选择的本机均值是缩放平均到达间隔的 {b['sim_ratio']:.1f} 倍。若只恢复到原字节量的名义请求率、保持同样的决策成本假设，这个数为 {b['full_ratio']:.3f}。这后一项是换算，未运行 2,048 端点的原字节量实验。

**单次计时覆盖范围有限。** 实现用单调时钟包围代价求值、源端口反查和接纳登记。没有测量完成回调、网络遥测、远程状态同步和提交可靠性。多项仿真同时运行，缓存竞争和抢占会影响数值。该表不能作为生产控制器吞吐的证明。

在 1,024 端点、原量短窗口的实际回放中，联合策略的本机均值和各次 P95 的平均为 {r['mean_us']:.1f}、{r['p95_us']:.1f} μs，对应名义到达间隔 {r['full_gap_us']:.1f} μs。若需要并行处理，还需解决各控制器争用同一资源时的状态一致性问题。

[计时范围和复杂度](../docs/model.md) · [规模表](../results/scale.csv) · [扩展组](../results/scale2k.csv) · [原量组](../results/largefull.csv)
""",'small')
