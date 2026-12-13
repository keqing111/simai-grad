"""Print report on communication-aware AllReduce ranking, generated from paired runs."""
from __future__ import annotations
import argparse
import math
import pandas as pd
from .document import Book
from .graphics import Svg,TEAL,ORANGE,NAVY,WHITE,MUTED,INK,BLUE,LINE,curves
from .lab import ROOT
from .review import grid,percent
from .portfolios import OUT,BASE,cases,topology
from .layout_audit import verify,contrast,signature,choices
from .study import write_csv,sha
from .diagnostics import read
from . import layout_supplement as supp,rail_report,pair_chapter,shards_rounds

FAST='fast_dense'
NAMES={'plain':'原序','kitor':'近邻重排','group':'同向分组','best':'统一择序',
       'auto':'择序加换位','random':'独立随机择优','sample':'统一随机择优','lane_only':'仅在原序换位'}
DENSITIES=(4,16,24,32)


def rounds(n):
    if n<2 or n&(n-1):raise ValueError('power of two leaves required')
    return [(i,*(i^(1<<b) for b in range(n.bit_length()-1))) for i in range(n)]


def parity_diagram():
    g=Svg(322,'四个机架的两轮递归配对。对角位置不会直接通信。')
    for t in (0,1):
        dx=500*t
        g.box(dx+4,2,489,316,'#f1f6f8',12)
        g.label(dx+25,43,['相邻放置','按奇偶性放置'][t],INK,26,bold=True)
        pts=[(dx+116,108),(dx+375,108),(dx+116,226),(dx+375,226)]
        slow={0:'慢脊 1',1+2*t:'慢脊 2'}
        for v in rounds(4):
            for j,w in enumerate(v[1:]):
                if w<v[0]:continue
                bad=v[0] in slow and w in slow
                g.line(*pts[v[0]],*pts[w],ORANGE if bad else TEAL,6,j==1)
        for i,(x,y) in enumerate(pts):
            g.box(x-76,y-29,152,58,NAVY if i in slow else '#d9e6eb',9)
            g.label(x,y+7,f'{i:02b}   '+slow.get(i,'健康'),WHITE if i in slow else INK,21,'middle',True)
        g.label(dx+245,300,['首轮出现一对异向慢叶','两轮均为慢叶与健康叶配对'][t],
                ORANGE if not t else TEAL,22,'middle',True)
    return g.end()


def point(d,c,base,target,rule=FAST):
    return contrast(d[d['count']==c],base,target,rule,rule)


def interval(r):
    return f"{r['gain']:.2f}% [{r['lo']:.2f}, {r['hi']:.2f}]".replace('-','−')


def front(book,d):
    a=point(d,16,'plain','best')
    b=point(d,32,'best','auto')
    book.page('硕士毕业设计   /   数据中心网络   ·   SimAI 研究报告',
              '异构上联下的 AllReduce 机架配对与分片调度',f"""
**问题**　部分机架的上联降速后，递归折半与加倍中的哪些通信伙伴组合会拖慢整轮？在不改变每个端点输入、集合语义和数据总量的条件下，能否通过改变通信次序降低这一代价？

## 两个相关的机制

**一　让大分片避开不利配对。** 按每轮最差机架对选择统一排列。受影响机架不超过一半时，奇偶排列能保证它们只与健康机架通信。其他并列最优的排列也能避开异向慢叶配对。

**二　把无法消除的冲突分散到不同机架。** 在四个独立归约分片内分别轮换同类机架的位置。只有连续流量模型估计的瓶颈代价下降时才换位。

## 独立验证中两个不同的比较

| 128 端点，每端点 4 MiB | 对照 | 配对降幅与 95% 区间 |
|---|---|---|
| 16 / 32 机架降速 | 统一择序对原序 | {interval(a)} |
| 32 / 32 机架降速 | 加入换位对统一择序 | {interval(b)} |

两行均在健康路径间等分消息。前一行检验第一项能否消除大分片冲突，后一行检验第二项的增量。**两项改善发生在不同条件，不能相加。**

*依据 {a['n']} 个配对布局种子。表中为带全局轮屏障的通信阶段时长。第 15 页补充 1,024 端点的独立布局。第 17、18 页另测只等待交换双方就绪的情况。仿真不含 GPU 计算、真实 NCCL 内核、故障探测和实际重配置延迟。*
""",'cover')


def directions(book):
    book.page('研究决策   /   机制复现与筛选','为什么继续研究集合通信的机架配对',"""
使用同一 SimAI 网络后端研究训练和推理中的六类问题。每条线独立定义工作负载和计时边界。下表比较证据强弱，不把不同任务的百分比当作统一排行榜。

| 方向 | 对照后的发现 | 研究决策 |
|---|---|---|
| [分离式推理 KV 迁移](../reports/primary.md) | 64 端点，固定接收端的路径选择比逐链路计数快 2.68%，短流慢 2.07%。联合选端选路比特定分阶段策略快 8.40% | 保留为完整对照研究。联合收益依赖可选接收端 |
| [多作业 AllReduce](../docs/stagger.md) | 128 端点、256 KiB 异周期下，预约加调序比手工错峰快 1.85%，周期抖动后仅 0.02%。同步折半加倍更快，32 KiB 时顺序相反 | 调度增益会被集合算法选择覆盖 |
| [多接收端拥入](../docs/incast.md) | 256 端点，按接收端前序字节错峰使 BSSI 八槽的平均作业时间缩短 5.27%，P99 流耗时反而增加 2.01% | 保留错峰机制。重新排序缺少独立增益 |
| [扩容时权重分发](../docs/fanout.md) | 128 端点，32 块，二项式流水与短链组合在两条上联时快 6.67%，四条时慢 17.61% | 过订阅时有价值。分块数改变优胜者 |
| [MoE 专家分发](../docs/exchange.md) | 256 端点下，配额分流对同 QP 数的分片基线缩短 5.63% 至 16.26%。热点场景下对单路径计数几乎无增益 | 在单消息尾延迟或 QP 数受限时保留计数方案 |
| [异构 AllReduce](../docs/hetero.md) | 128 端点，等频降速方向下简单分组比原序快约 14%，稀疏随机降速反而慢 10.72% | 先追踪最慢机架对，再检验分片独立排列 |

## 各条线的复现范围

原论文机制、工作负载假设和简化项均随各方向的原表保留。结合算法时同时做单独替换与联合替换。作者实现的 [MCCL 复验](../docs/mccl_plan.md) 单集合实验采用两机八路网络，无法直接提供本文多叶拓扑的同条件排名。

[ARK 原字节量重放](../reports/ark.md)共 14 次。20 QPS 时平均流完成时间降幅为 16.62%，原图标注为 28.9%。30 QPS 两者均约 13.8%。同一组 1,000 个请求在七档负载下共享输入序列，只能复验趋势。未得到原始随机记录，不能把偏差归于单个因素。

选题还取决于能否在没有私有数据和 GPU 的条件下证明通信依赖无误、复现强对照，并把失败原因落实到具体链路或轮次。AllReduce 具备这些条件。
""",'dense')


def methods(book):
    book.page('基础复现   /   模型、控制变量与度量','把递归算法还原成可检查的通信步骤',"""
一轮归约的输入为每个端点相同大小的向量。每个机架挂接 4 个端点，每个端点以 200 Gbit/s 接入叶交换机。每个叶连接 4 个脊交换机，单链路 100 Gbit/s。随机选取一部分机架，每个选中机架的一条双向上联降为 25 或 50 Gbit/s，降速方向独立均匀抽取，运行内保持不变。

## 先在叶内归约，再跨叶交换

采用 [Rabenseifner 递归折半与加倍的通信结构](https://www.cug.org/5-publications/proceedings_attendee_lists/2004CD/S04_Proceedings/pages/Authors/Rabenseifner/Rabenseifner.pdf#page=3)。128 个端点、每端点 4 MiB 时，每个端点每轮发送量如下。

| 阶段 | 轮数 | 每个端点依次发送 | 依赖 |
|---|---|---|---|
| 叶内折半 | 2 | 2 MiB、1 MiB | 物理编号异或 1、2 |
| 跨叶折半 | 5 | 512、256、128、64、32 KiB | 逻辑叶编号每次翻转一位 |
| 跨叶加倍 | 5 | 32、64、128、256、512 KiB | 反向经过相同伙伴 |
| 叶内加倍 | 2 | 1 MiB、2 MiB | 汇齐四份结果 |

每轮等最慢的队列对（QP）收到最后确认再开始下一轮。对于 N 个端点、每个输入 S 字节，总发送量为 2(N−1)S，跨叶发送量为 (N/2−2)S。128 端点时分别为 1,016 MiB 和 248 MiB。分组只改伙伴关系，保留每轮字节和轮数。

## 实际转发与完成核对

在 [SimAI](https://github.com/aliyun/SimAI/tree/cef83f9ddd96540e3e9f48934f11335d52d54fce) 包级后端中，使用 DCQCN、9,000 字节净荷和每跳 500 ns 传播延迟。以选源端口的方式控制实际 ECMP 路径，在源叶上行端口核验数据包。逐 QP 对照原始 FCT 记录和仿真回调，按数据区间与贡献者集合验证归约和收集过程。见[检查器](../src/lanecert.py)。

*一个端点对应一个独立接入端口。叶内消息同样经过接入链路。只控制正向数据包的路径，反向确认包由交换机另做 ECMP 选路。分片按 4 字节对齐。*
""",'small')
    pic=book.figure('parity',parity_diagram(),'四叶示例。实线对应异或 1，虚线对应异或 2。橙色连线表示两个不同方向降速的叶被直接配对。')
    book.page('贡献一   /   递归通信伙伴','用编号奇偶性隔开降速方向不同的机架',f"""
同一轮如果每个叶仅与一个伙伴叶交换，途经脊 p 的单向容量等于源上联和目的下联的较小值。某一方向降至 25 Gbit/s 时，两叶同向降速仍共有 325 Gbit/s。若降速方向不同，路径合计只剩 250 Gbit/s。主实验只用健康路径，容量分别为 300 和 200 Gbit/s。一次异向配对就可能拖住整轮。

{pic}

## 奇偶排列为什么能隔开慢叶

L 个叶的逻辑编号构成一个二进制超立方体，L 为 2 的幂。每轮翻转一位，因此配对两端的二进制 1 的数量必定一奇一偶。当慢叶数不超过 L/2 时，全部放到偶数类，任一慢叶在所有跨叶轮中的伙伴都健康。

只要有一个慢叶，至少一对伙伴的路径容量和不超过 300+r，r 为降速后的速率。这种排列让最差一对达到该上界。主动停用降速路径时，最差一对的上界与可达值均为 300。这个结论限于**连续净荷、统一排列、每叶至多一个慢方向**。整数切片、拥塞和端口竞争还会影响完成时间。

## 如何在五种候选排列中选择

将原序、同向分组、用健康叶补齐二幂块、近邻重排和奇偶排列纳入同一个候选集。先最小化所有存在异向配对的轮次的总净荷，再最小化异向配对自身净荷。各档都按此规则选择共享排列 best，同分取首项。因此慢叶不超过一半时，best 保证没有异向慢叶配对，仍可能出现同向慢叶互配。
""",'dense')
    tiles=book.figure('rack-shifts',supp.tile_chart(),
                      '同类四架示例。橙色列与异向机架配对，蓝色两列互为伙伴。统一时 A、B 各承担四个异向交换，换位后四架各承担两个。')
    book.page('贡献二   /   机架内独立分片','不能消除所有冲突时，分散单个机架的负担',f"""
当每个机架都有一条降速上联，只要某个降速方向的叶数为奇数，任一完美配对都至少留下一个异向对。统一排列下，某个机架的四个分片会同时面对不利伙伴。减少全网异向配对的数量，未必能加快最慢的一个机架。

{tiles}

## 从逻辑位置到四组物理伙伴

1. 在叶内完成两轮归约。每个叶上四个端点各拥有四分之一向量，每一份都含本叶四个端点的贡献。
2. 保持每个逻辑位置的降速类别不变。在同一类别的 m 个位置上，对第 j 份数据把物理叶循环移动 ⌊jm/4⌋ 个位置，j 取 0 到 3。四份分别采用自己的跨叶伙伴表。
3. 每份数据执行完整的跨叶归约和逆序收集。每个叶仍持有对应的完整归约分片，最后两次叶内加倍恢复整条向量。
4. 在共享排列和换位排列间选取。按连续分片比例计算每轮各有向上联的总净荷除以速率，再把各轮最大值相加。仅当换位的估计更小时才启用。由于两端同量、同路径反向交换，下联具有对应的相同净荷。

## 这个比较控制了什么

同类内换位保持每个逻辑位置的慢脊标签，因此每轮异向配对数量、总 QP 数和总字节一致。变化在于这些流由哪些物理叶承载。它允许一个叶内的不同端点在同一轮向不同伙伴发送。这里不传输额外副本，不改变任何归约元素的贡献来源。

## 估计值的局限

估计只考虑静态容量，忽略包头、整数切片、排队、拥塞反馈和决策延迟。在两种调度上都验证逐轮实际载荷下界。改善下界只提供启用换位的依据，不能保证每次都缩短实际耗时。尤其是大分片轮次只需稍有排队波动，就可能抵消小轮次节省的时间。

[算法与参数](../src/portfolios.py)　·　[冻结的复验方案](../docs/layout_protocol.md)　·　[已有工作和区别](../docs/layout_related.md)
""",'small')

def baselines(book):
    d=pd.read_csv(OUT/'hetero_main.csv')
    rows=[]
    for size,label in [(65536,'64 KiB'),(1048576,'1 MiB'),(4194304,'4 MiB')]:
        g=d[d.payload==size].groupby('method').span_us.mean()
        rows.append([label,*[f'{g[k]:.2f}' for k in ('whole','group_whole','dense','group_dense','group_fast')]])
    tab=grid(['输入','整条 QP','分组整条','比例','分组比例','分组稀疏'],rows)
    book.page('开发对照   /   保留未通过的方案','同向分组为什么只在特定布局下显得突出',f"""
最初为 32 个叶分别指定一条降速上联。四个脊方向各有 8 个降速叶，将叶按降速方向排序后，每个 8 叶子块能在最大的三轮跨叶折半中避免异向配对。下表是五种位置布局的平均完成时间，单位为微秒。

{tab}

**整条 QP** 在每个机架对为四条消息指派最早完成序列化的四个路径槽。**比例** 把每个发送者的消息按容量拆到四条路径。**分组稀疏** 在全机架总净荷上划分健康路径份额，把每个发送者与各份额重叠的部分合成 QP。详见[初始对照](../docs/hetero.md)。

## 两个反例让研究问题发生变化

- 另取 8 个随机布局，慢脊方向独立抽取。每个叶都降速时，4 MiB 输入的分组比例方案对未分组比例方案只快 1.34%。每种布局都至少有一类慢叶数量为奇数，无法保证任何跨叶轮完全同向配对。
- 仅 4 个叶降速时，同向分组平均使完成时间增加 10.72%。它把本可分开的慢叶挤在一起。种子 189 下，原序 564.05 微秒，分组 673.41 微秒。[完整压力组](../docs/hetero_stress.md)同时检查了分组信息误报和较轻降速。

## 进一步尝试的分片方案

在独立双叶流量上标定 6 种分流方法，允许较快的机架对在预计最坏时间的 102% 内选更少 QP。以补齐块的统一排列为例，32 个慢叶时，允许余量使平均 QP 数从 4,344 降至 2,951，网络耗时从 655.80 增至 662.53 微秒。102% 仅约束标定时的估计。双叶标定也没有刻画分片换位后的联合排队。独立复验改为固定分流方式，分别采用快路径等分和容量比例。[开发表](../results/diversity/portfolio_dev.csv)与[校准表](../results/diversity/portfolio_cal.csv)不参与独立区间估计。
""",'small')


def comparison(book,d):
    rows=[]
    for method in ('plain','kitor','group','sample','random','lane_only','best','auto'):
        v=d[(d.mapping==method)&(d.rule==FAST)].groupby('count').span_us.mean()
        rows.append([NAMES[method],*[f'{v[c]:.2f}' for c in DENSITIES]])
    tab=grid(['排列 / 慢叶数',*DENSITIES],rows)
    fast_rows=d[(d.rule==FAST)&d.mapping.isin(['plain','kitor','group','sample','random','lane_only','best','auto'])]
    strongest=[]
    for c in DENSITIES:
        g=d[(d['count']==c)&(d.rule==FAST)]
        candidates=g[g.mapping.isin(['plain','kitor','group','sample','random'])]
        k=candidates.groupby('mapping').span_us.mean().idxmin()
        v=point(d,c,k,'auto')
        strongest.append([c,NAMES[k],interval(v),f"{v['wins']} / {v['ties']} / {v['losses']}"])
    strong=grid(['慢叶数','最短的对照均值','完整方案降幅','胜 / 平 / 负'],strongest)
    book.page('独立复验   /   128 端点   ·   4 MiB','与固定排列、已发表方法和随机搜索比较',f"""
每个机架对把单条消息在所有未降速的路径间等分。下表是 {d.seed.nunique()} 个布局种子中的平均完成时间，单位为微秒。降速数为机架数，所有档位的机架总数均为 32。

{tab}

近邻重排取 [Kitor 算法 4.2](https://queensu.scholaris.ca/server/api/core/bitstreams/0e07c19d-be4b-46e8-9338-48e2172c689c/content#page=85) 的伙伴扩展次序，用两叶路径容量和的倒数定义距离。按同一序列化估计从 8 个候选中选择统一随机或独立随机排列。后者允许四个分片完全独立重排。仅在原序换位一行去掉了第一次择序。

## 对照选择对结论的影响

{strong}

在每档的前五个外部对照中按**跨种子平均**取最短者。表中的降幅按种子先计算 100×(1−完整方案耗时/对照耗时) 后再求均值。区间用 10,000 次种子配对重采样估计。按均值事后选择对照，这组区间只作描述。

*上表含 {len(fast_rows)} 条快路径策略记录、{len(fast_rows.drop_duplicates(signature))} 个不同输入。计入容量比例分流后，确认组共 {len(d)} 条记录、{len(d.drop_duplicates(signature))} 个不同输入。同一布局种子的四档降速叶集合嵌套。*
""",'dense')
    seen=choices('confirm',d)
    rows=[]
    for c in DENSITIES:
        u=point(d,c,'plain','best')
        v=point(d,c,'best','auto')
        w=point(d,c,'plain','auto','dense')
        rows.append([c,f"{u['gain']:.2f}%",f"{v['changed']} / {v['n']}",interval(v),f"{w['gain']:.2f}%"])
    tab=grid(['慢叶数','择序对原序','换位次数','换位对择序','比例分流¹'],rows)
    series=[(name,[point(d,c,base,target)['gain'] for c in DENSITIES]) for name,base,target in
            (('择序对原序','plain','best'),('换位对择序','best','auto'),('组合对原序','plain','auto'))]
    pic=book.figure('layout-gains',curves(list(DENSITIES),series,'降速机架数','整轮耗时降幅',pct=True,categorical=True),
                    '同一快路径等分下的三组配对比较。横轴为四个独立展示的退化密度，负数表示变慢。')
    tab2=grid(['慢叶数','原序','分组','补齐块','近邻','奇偶排列'],
              [[r[k] for k in ('count','plain','group','pad','kitor','parity')] for r in seen])
    book.page('消融   /   机制启用率与对照','两个机制分别在什么条件下起作用',f"""
{pic}

{tab}

*¹ 最后一列另用四路径容量比例分流，比较完整方案与原序。两边均为 5,632 个 QP。快路径等分下换位前后的 QP 总数也相同，但择序相对原序可能改变 QP 数。*

## 每种基础排列入选的次数

{tab2}

同一候选集内的原序有时已经满足最坏容量要求。多种逻辑排列相同时按代码顺序归类。全部机架慢链路方向数量不均时，按同类轮换有机会降低最坏端口负荷。实际耗时还会受消息粒度与排队影响。

[逐策略记录](../results/diversity/portfolio_confirm.csv)　·　[全部配对结果](../results/diversity/portfolio_pairs.csv)　·　[交互图表](../reports/layout.html)
""",'dense')


def case_detail(d,out=None):
    # Causality and QP ordering were checked by the main audit. Decompose two preselected cases.
    records=[]
    for c in (32,24):
        for method in ('best','auto'):
            work=BASE/f'n128-m4194304-c{c}-r25-s8302-{method}-fast_dense-o0'
            table_row=d[(d['count']==c)&(d.seed==8302)&(d.mapping==method)&(d.rule==FAST)].iloc[0]
            if sha(work/'fct.txt')!=table_row.fct_sha:raise ValueError('unmatched log')
            rows=pd.DataFrame(read(work))
            net=topology(128,c,25,8302)
            slow=dict(net.slow_links)
            start=0
            for t,stage in rows.groupby('step'):
                end=int(stage.finish_ns.max())
                if stage.ready_ns.nunique()!=1 or stage.ready_ns.iloc[0]!=start:
                    raise ValueError('non-barrier transfer')
                degree={}
                for u,v in zip(stage.src,stage.dst):
                    a,b=u//4,v//4
                    if a in slow and b in slow and slow[a]!=slow[b]:
                        degree.setdefault(a,set()).add(u%4)
                records.append(dict(count=c,mapping=method,step=t,span_ns=end-start,
                                    peak_mixed=max(map(len,degree.values()),default=0),
                                    qps=len(stage),total=int(stage['bytes'].sum())))
                start=end
            if not math.isclose(start/1000,table_row.span_us):raise ValueError('incorrect span')
    if out:write_csv(out,records)
    return pd.DataFrame(records)


def checked_examples(d,save):
    """Prefer the QP trace. Allow a checkout with only the published round table."""
    path=OUT/'portfolio_examples.csv'
    present=any((BASE/f'n128-m4194304-c{n}-r25-s8302-{m}-fast_dense-o0').exists()
                for n in (24,32) for m in ('best','auto'))
    if present:
        a=case_detail(d)
    else:
        a=pd.read_csv(path)
    if len(a)!=56 or a.isna().any().any() or not a.peak_mixed.isin(range(5)).all():
        raise ValueError('missing or invalid example records')
    for n in (24,32):
        for m in ('best','auto'):
            row=d[(d['count']==n)&(d.seed==8302)&(d.mapping==m)&(d.rule==FAST)].iloc[0]
            g=a[(a['count']==n)&(a.mapping==m)].sort_values('step')
            if (list(g.step)!=list(range(14)) or g.qps.sum()!=row.qps or g.total.sum()!=row['bytes']
                    or (g.span_ns<=0).any() or (g.qps<=0).any()
                    or g.span_ns.sum()!=round(row.span_us*1000)
                    or list(g.total)!=[128*(2**(21-min(i,13-i))) for i in range(14)]):
                raise ValueError('example does not match the paired record')
    if save and present:write_csv(path,a.to_dict('records'))
    return a


def examples(book,d,save):
    a=checked_examples(d,save)
    rows=[]
    for c in (32,24):
        s=a[a['count']==c]
        for i in [2,3,4,5,6]:
            t=s[s.step==i].set_index('mapping')
            x,y=t.loc['best'],t.loc['auto']
            if x.qps!=y.qps or x.total!=y.total:raise ValueError('incorrect control')
            rows.append([c,i-1,int(x.qps),f'{x.peak_mixed} → {y.peak_mixed}',
                         f'{x.span_ns/1000:.2f}',f'{y.span_ns/1000:.2f}'])
    tab=grid(['慢叶','折半轮','QP','最坏叶冲突数','统一 / µs','换位 / µs'],rows)
    book.page('逐轮复核   /   同一布局种子 8302','同样数量的 QP，为什么换位有时反而慢',f"""
两个案例来自独立组运行后的机制分析，使用快路径等分。每行统计跨叶折半的一个逻辑轮次，冲突数为任一物理叶上同时与异向慢叶配对的分片数的最大值。各叶总共四个分片。

{tab}

## 32 个慢叶时，首轮的拥挤程度下降

统一与换位方案均发出 3,696 个 QP。两者每个分片在五轮折半中的平均异向配对总数都是 41。换位后首个跨叶折半轮最坏的一个机架只余一个分片与异向机架通信，该轮从 97.92 缩短为 80.71 微秒。含叶内步骤及加倍的总时长从 665.62 缩短为 613.11 微秒。

## 24 个慢叶时，局部节省被首轮抵消

第三个跨叶折半轮从 26.68 缩短到 23.23 微秒。首轮则由 64.45 延长为 71.12 微秒，整次 AllReduce 由 569.07 增至 575.01 微秒。这里的监测足以定位慢在哪一轮。没有逐包队列时序，不能将全部差异归因于某个拥塞控制事件。

[完整 14 轮记录](../results/diversity/portfolio_examples.csv)　·　[核对脚本](../src/layout_book.py)
""",'dense')

def extensions(book,extent,limits):
    rows=[]
    for (n,c),g in extent.groupby(['ranks','count']):
        def effect(base,target):
            return contrast(g,base,target,FAST,FAST)
        u=effect('plain','best')
        v=effect('best','auto')
        w=effect('random','auto')
        rows.append([n,int(c),f"{v['target_us']:.2f}",percent(u['gain'],2),percent(v['gain'],2),
                     percent(w['gain'],2),f"{w['wins']}/{w['n']}"])
    summary=grid(['端点','慢叶','完整 / µs','择序¹','换位²','对随机³','胜出³'],rows)
    rows=[]
    for (c,r,p,s),g in limits.groupby(['count','rate','payload','service_ns']):
        if c==0:label='健康'
        elif s:label='串行 10 ns'
        elif r==50:label='慢速 50 G'
        else:label='64 KiB' if p==65536 else '1 MiB'
        x=contrast(g,'plain','auto',FAST,FAST)
        y=contrast(g,'plain','auto','dense','dense')
        z=contrast(g,'auto','auto','dense',FAST)
        rows.append([label,c,percent(x['gain'],2),percent(y['gain'],2),percent(z['gain'],2),f"{x['wins']}/{x['n']}"])
    extra=grid(['条件','慢叶','快路径内','比例内','快路径对比例','胜出⁴'],rows)
    book.page('外推检验   /   规模与失效边界','增加机架、降低速率差异或缩短分片后再检验',f"""
## 另外两个网络规模

{summary}

*¹ 统一择序对原序。² 加入换位对统一择序。³ 完整方案对八次独立随机分片排列中的估计最优者。第 3 列为平均耗时，后三组为降幅。每档仅 4 个布局，保留逐组方向，不作稳定概率估计。*

## 128 端点的控制实验

{extra}

*各行共用 8501 至 8506 六个新种子。第 3、4 列在同一分流规则内比较完整方案与原序。第 5 列在完整方案内单独替换分流方式。⁴ 快路径内的胜出数，零差不算胜。除表内指出的变化，使用 4 MiB、慢链路 25 Gbit/s、理想控制。*

串行控制按全网一个控制器、每个 QP 依次付出 10 ns 计算。它用于测试 QP 数变化的代价。扩展组把每个叶的上联数固定为 4，并维持每个叶 4 个端点的比例。

[规模组原表](../results/diversity/portfolio_extent.csv)　·　[适用边界原表](../results/diversity/portfolio_limits.csv)
""",'dense')


def archive(book,d):
    index=pd.read_csv(OUT/'portfolio_audit.csv')
    names={'dev':'基础探索','map':'排列探索','lane':'分片探索','cal':'双叶标定',
           'confirm':'确认组','extent':'规模复验','limits':'控制组'}
    tab=grid(['组别','表行','组内输入','QP 数','净荷 / GB'],
             [[names[r.suite],int(r.rows),int(r.unique),f'{r.qps:,}',f'{r.bytes/1e9:.2f}']
              for r in index.itertuples()])
    book.page('复现与复核   /   从输入到结论','哪些数据能独立核对',f"""
{tab}

组内输入按布局、种子、通信计划、控制参数和二进制版本区分。QP 数与净荷按执行记录累计。重复输入不能增加独立样本量。另列[200 条补充记录](../results/diversity/shards_receipts.csv)、[64 次换位消融](../docs/layout_swap.md)、[84 次独立复验](../docs/shards_holdout.md)、[283 次同步复验](../docs/pair_protocol.md)和作者实验。

## 三个层次的核对

1. 下载[研究分支](https://github.com/keqing111/simai-grad/tree/research/simai-lab)，按[环境说明](../README.md)安装 Python 依赖。使用第一条命令从汇总表重建配对并检查相同输入的结果是否一致。
2. 构建 SimAI 后，运行种子 8302 的样例。8 条策略记录对应 7 个不同输入，检查 27,824 条 QP 完成记录。重跑完整实验时保留每一次的输入、拓扑、参数、出口计数和原始日志。
3. 生成报告只需要代码和公开汇总表。逐轮示例默认读取 56 行记录，有对应仿真目录时改用日志并校验。PDF 需要 WeasyPrint 和中文字体，运行 `python3 tools/fonts.py` 获取字体。补充实验见[同类换位](../docs/shards_control.md)和[八分片复验](../docs/shards_scale.md)。

~~~bash
python3 -m tools.check_allreduce
python3 -m src.layout_book --pdf
# 以下需要构建 SimAI
python3 -m tools.check_allreduce --sample 8302
python3 -m src.portfolios cal --workers 2
for g in dev map lane confirm extent limits; do
    python3 -m src.portfolios "$g" --workers 2
done
python3 -m src.layout_audit --raw --write
~~~

[全部复验规则](../docs/layout_protocol.md)　·　[实现入口](../src/portfolios.py)　·　[汇总审计](../results/diversity/portfolio_audit.csv)　·　[图表与报告源码](../src/layout_book.py)
""",'dense')


def generate(preview=False):
    d=pd.read_csv(OUT/'portfolio_confirm.csv',float_precision='round_trip')
    b=Book(ROOT/('logs/draft' if preview else 'reports'),'异构上联的机架配对与分片调度')
    if preview:
        full=d.groupby('seed').size()
        d=d[d.seed.isin(full[full==52].index)]
    else:verify(d,cases('confirm'))
    front(b,d)
    directions(b)
    methods(b)
    baselines(b)
    comparison(b,d)
    if len(d)==624:supp.diagnostic(b,d)
    examples(b,d,not preview)
    if preview:
        files=[OUT/f'shards_{tag}.csv' for tag in ('control','oracle')]
        if all(x.exists() for x in files):
            e=pd.concat([pd.read_csv(x) for x in files])
            if len(e)==80:
                supp.strong(b,e)
                supp.alternate(b)
    if not preview:
        x,y=[pd.read_csv(OUT/f'portfolio_{name}.csv',float_precision='round_trip')
             for name in ('extent','limits')]
        verify(x,cases('extent'))
        verify(y,cases('limits'))
        e=supp.shard_data()
        supp.strong(b,e)
        supp.alternate(b)
        extensions(b,x,y)
        supp.width(b,e)
        holdout=shards_rounds.load()
        supp.holdout(b,holdout)
        supp.planner_page(b)
        pair_chapter.pages(b)
        rail_report.pages(b)
        supp.advice(b,d,y,holdout[0])
        archive(b,d)
    return b


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pdf',action='store_true')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    generate(a.preview).save('layout',pdf=a.pdf,strict=True)
