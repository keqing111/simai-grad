"""Evidence from public request arrivals, including prefix reuse sensitivity."""
from .review import percent,grid
from .findings import study,gain,A,B,CA
from .regimes import cases

LABELS={'conversation':'对话','toolagent':'工具','synthetic':'合成'}


def occupied(d):
    """Count admissions sharing either chosen trunk with at least one active flow."""
    counts=[]
    windows=[]
    for policy in B:
        x=d[d.policy==policy]
        busy=x.n*x.collision
        if x.empty or not (x.collision.between(0,1)&((busy-busy.round()).abs()<1e-7)).all():
            raise ValueError('invalid overlap count')
        windows.append(sorted(x.n))
        counts.append(f'{int(busy.round().sum()):,}')
    if windows[0]!=windows[1]:raise ValueError('unmatched window sizes')
    return ' / '.join(counts)


def trace_line(d):
    x=d.iloc[0]
    label=LABELS[x['shape']]+('·打散' if x.jitter else '·原序')
    return [label,f"{d.link_load.mean():.3f}",*[percent(gain(d,p)) for p in (A,CA,B)],
            percent(gain(d,B,'p95_us'))]


def cache_effect(d):
    pair=('netkv+social','joint+social')
    data={key:gain(d,pair,metric,True) for key,metric in
          [('network','mean_us'),('proxy','mean_total_us'),('bytes','bytes')]}
    data['different']=100*d.differing.sum()/d.n.sum()
    return data


def trace_page(book):
    natural,stamp=study('natural'),study('timestamp')
    header=['来源','负载','A 对预留','A 对计数','B 对两阶段','B 的 P95 降幅']
    raw=grid([*header,'占用次数'],[[*trace_line(d),occupied(d)] for d in cases(natural)])
    normalized=grid([*header,'占用次数'],[[*trace_line(d),occupied(d)] for d in cases(stamp)])
    book.page('公开轨迹　/　到达时间','请求时间戳的粒度会改变判断吗',f"""
[Mooncake 公开序列](https://github.com/kvcache-ai/Mooncake/tree/e6b51fa73d506b91af3c5ee1973975d238deb0b1/FAST25-release)提供输入长度和请求到达时刻。两条线上序列各有 1,180 个不同时间戳，常隔约 3 秒，同一时刻有多条记录。把同桶请求同时注入会放大突发。为此增加了“打散”对照，按原顺序在桶内均匀分布，最长 3 秒。

### 保留字节量和原始时间尺度

两条线上序列各取 5 个互不重叠的 384 请求窗口，每个窗口配一个端点种子。每 token 128 KiB。负载按输入字节、首尾时间差和源叶上联容量计算。前三个效果列是平均 FCT 降幅，第四列是联合选择相对两阶段的 P95 降幅。

{raw}

占用次数按“两阶段 / 联合”列出。每种策略的 1,920 个请求中，接纳时所选上联或下联已有传输就计一次。两个打散组都没有这种重叠，两种策略的平均时间也几乎相同。

### 在相同负载下比较到达形态

每个种子使用完整对话 12,031 条，工具调用 23,608 条，另有合成 3,993 条。字节同除 128，调整各序列的时间间隔，使负载均为 0.65。占用次数合计四个端点种子。各种子共享请求记录。

{normalized}

### 能从这些记录推断什么

打散后，完整对话序列仍有链路竞争和联合调度收益。上下两表同时改变了时间尺度、载荷、采样窗口和端点种子，不能把差距归给单一因素。请求到达时刻代替了不可见的预填充结束时刻，64 个端点和候选由仿真指定。不能据此还原真实微突发或推算线上时延。见[抽样协议](../docs/traces.md)、[原字节窗口](../results/natural.csv)和[全序列回放](../results/timestamp.csv)。
""",'dense')


def cache_page(book):
    d=study('mixedcache')
    net=d[d.policy.str.startswith('netkv+')]
    r1,r2=[],[]
    for group in cases(d):
        x=group.iloc[0]
        fields=cache_effect(group)
        label=LABELS[x['shape']]+f" · {int(x.cache_blocks)} 块"+(' + 排队' if x.penalty else '')
        r1.append([label,*[percent(fields[k],2) for k in ('different','network','proxy','bytes')]])
        r2.append([label,*[percent(gain(group,(p,B[1]),'mean_total_us',True)) for p in
                          ('netkv+ark','netkv+rescap','rack+social','joint+rescap')]])
    book.page('公开轨迹　/　非等价接收端','前缀复用会使接收端和字节量一起改变',f"""
按文件顺序取前 1,500 条预热，每个随机接收端按 LRU 留下 32 或 128 个完整的 512 token 块。两份记录的边界均切开了同一时间桶，假设预热已完成。冻结前缀集合后取 2,048 条请求，各有四个显存足够的候选。扣减连续命中前缀，保留末块。

### 与单层 NetKV 接收端选择比较

两种方法选路都使用 social。下表“差异请求”指候选传输字节数不全相同的请求占比，其余列是 joint+social 相对 netkv+social 的降幅。负的字节降幅表示多传了数据。网络时间使用真实包级仿真记录，代理总时间另加外生接收端代价。

{grid(['来源与配置','差异请求','平均 FCT','代理总时间','总字节'],r1)}

### 更换路径策略或去掉旧流代价

各列为 joint+social 相对表头对照的平均代理总时间降幅。两阶段按网卡与机架在途数选端，联合选择还使用候选字节量和外生代价，差距不能只归于选择顺序。相对 joint+rescap 同时加入源网卡和旧流影响。

{grid(['来源与配置','NetKV + ARK','NetKV + rescap','两阶段','joint+rescap'],r2)}

### 代理代价的含义

排队组为每个请求的每个候选独立抽取批量（均匀 1 至 16）和队长（泊松均值 4），迭代耗时假设为 65 + 10 × 批量 μs。各策略复用样本，队列不共享。每组 6 个种子，未命中时负载 0.65。字节除以 128，外生代价未缩放。其余组代理时间等于网络时间。

按 [NetKV 第五节](https://arxiv.org/pdf/2606.03910#page=5)，同源计数最多按 16 条计。{net.n.sum():,} 次选端中，{net.cap_hits.sum():,} 次超过上限，{net.cap_changes.sum():,} 次与当时不封顶的选择不同。没有建模动态缓存反馈或真实首 token 时延。见[条件说明](../docs/traces.md)与[配对结果](../results/effects/mixedcache.csv)。
""",'dense')


def tie_page(book):
    from .cache_ties import effects,CASES,FIRST,TIED,FREE
    from .review import table
    sample=table('cache_ties')
    results=effects().set_index(['case','baseline','new','metric'],verify_integrity=True)
    first,second,shares=[],[],[]
    for i in CASES:
        d=sample[sample['case']==i]
        label=LABELS[d.iloc[0]['shape']]+f" · {int(d.cache_blocks.iloc[0])} 块"
        fixed=results.loc[(i,FIRST,TIED,'mean_us')]
        extra=results.loc[(i,TIED,FREE,'mean_us')]
        shares.append(100*(fixed.baseline_value-fixed.new_value)/(fixed.baseline_value-extra.new_value))
        first.append([label,percent(100*d.min_tied.sum()/d.n.sum(),2),f'{int(d.moved.sum()):,}',
                      f'{fixed.baseline_value:,.2f}',f'{fixed.new_value:,.2f}',percent(fixed.gain_pct,2)])
        second.append([label,f'{extra.new_value:,.2f}',percent(extra.gain_pct,2),
                       f"{extra.ci95_low:.2f} 至 {extra.ci95_high:.2f}".replace('-','−'),
                       percent(results.loc[(i,TIED,FREE,'p95_us'),'gain_pct'],2),
                       percent(-results.loc[(i,TIED,FREE,'bytes'),'gain_pct'],2)])
    book.page('补充对照　/　等长前缀','只在最省流量的接收端之间选，能快多少',f"""
上页不含排队代价的四组中，单层 NetKV 给候选字节数乘以相同的正数，按输入顺序取最小值。即使四个候选不全相同，最少字节也常有并列。观察到这种情况后，另跑了 24 次包级仿真。

### 第一步，保持每条请求的传输量不变

保留全部并列最小的候选及其原顺序，再用 social 同时选端和路径。原对照先取排在最前的最小者，再用 social 选路。每行六个种子，合计 12,288 条请求。并列率以全部请求为分母，换端数按同一请求的两种选择统计。时间为平均 FCT，单位 μs。

{grid(['配置','并列率','换端数','按顺序','看网络','降幅'],first)}

### 第二步，允许联合策略多传数据

恢复全部四个候选，保留相同的联合评分。下表相对上表“看网络”一列计算耗时降幅，负值为变慢。末列为总字节的**增幅**。区间为按端点种子配对的平均降幅 95% 区间，单位为百分比。

{grid(['配置','全部候选 μs','降幅','区间','P95 降幅','字节增幅'],second)}

### 哪一步节省了更多时间

将第一步减少的微秒数除以两步合计减少的微秒数，四行依次为 **{'、'.join(percent(s,2) for s in shares)}**。从按顺序选端开始，大部分收益在保持最少字节时就能得到。工具组 128 块时，第二步的平均降幅区间跨零，P95 反而变慢。

每行复用相同的预热、请求时刻、候选和端点种子。限制候选后，各流的目的地和后续拥塞仍会相互影响。对照解释整段窗口的策略差异，不能把两步降幅相加。仅覆盖这两个冻结前缀窗口，未涵盖 NetKV 的多层网络或外生排队项。

[额外 24 次记录](../results/cache_ties.csv) · [候选筛选和逐流复核](../src/cache_ties.py) · [原始比较](../results/mixedcache.csv)
""",'dense')
