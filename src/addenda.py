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
    df=table('fidelity')
    d=df[df.metric=='mean_us']
    data=[shift_line(r) for r in d.to_dict('records')]
    changed=int((d.full*d.compressed<0).sum())
    peak=max(abs(d.change))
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

这项检查固定每次 1,000 条请求。1/256 的规模组仍需单独解释。详见[缩放协议](../docs/diagnostics.md)与[平均、P95、P99 配对表](../results/fidelity.csv)。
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
