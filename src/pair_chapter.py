"""Printable synchronization controls and a measured trace excerpt."""
from .graphics import Svg,TEAL,ORANGE,NAVY,MUTED,INK,LINE
from .pair_audit import checked
from .pair_example import selected,example
from .review import grid


def timing_chart(table):
    g=Svg(365,'同一 128 端点 AllReduce 在两种同步规则下的前五个跨机架轮次')
    for i,(label,color) in enumerate((('全局同步',NAVY),('伙伴同步',TEAL),('提前启动的时间窗',ORANGE))):
        x=[93,306,522][i]
        g.box(x,13,36,16,color,3)
        g.label(x+47,31,label,INK,22)
    g.label(971,31,'时刻 / µs',MUTED,20,'end')
    def loc(t):return 96+(t-130000)*(875/190000)
    for t in [130,160,190,220,250,280,310]:
        x=loc(t*1000)
        g.line(x,54,x,326,LINE)
        g.label(x,354,t,MUTED,20,'middle')
    for j,step in enumerate(range(2,7)):
        y=57+55*j
        g.label(76,y+29,f'第 {j+1} 轮',MUTED,20,'end')
        d=table[table.step==step].set_index('scope')
        for idx,(mode,color) in enumerate((('global',NAVY),('pair',TEAL))):
            r=d.loc[mode]
            a,b,c=map(loc,[r.start_ns,r.last_start_ns,r.end_ns])
            if not 90<=a<=b<c<=980:raise ValueError('unexpected time axis')
            if b>a:g.box(a,y+21*idx,b-a,16,ORANGE,2)
            g.box(b,y+21*idx,c-b,16,color,2)
    return g.end()


def trace_page(book,local,clocks):
    row=selected(local)
    trace=example(local)
    fig=book.figure('pair-overlap',timing_chart(trace),
                    '同一时间轴上，每条从首个 QP 的启动时刻延伸至该轮最后确认。橙色从最早启动延伸至本轮最后一对启动。')
    first=trace[(trace.scope=='pair')&(trace.step==2)].iloc[0]
    second=trace[(trace.scope=='pair')&(trace.step==3)].iloc[0]
    rows=[]
    for c,label,m in [(16,'原序','plain'),(16,'择序','best'),(32,'择序','best'),(32,'换位','auto')]:
        r=clocks[(clocks.suite=='confirm')&(clocks['count']==c)&(clocks.mapping==m)].iloc[0]
        rows.append([c,label,*[f'{x:.2f}' for x in (r.global_us,r.fixed_us,r.pair_us,
                                                      r.saved_wait_us,r.duration_change_us)]])
    tab=grid(['慢叶','排列','全局 G','固定时长 H','伙伴 P','G − H','P − H'],rows)
    book.page('执行时间线   /   同一输入、不同等待范围','提前开始后，各次传输的时长也发生了变化',f"""
布局 8302，128 端点、全体机架降速、启用分片换位。全局等待时完成于 {row.global_ns/1000:.3f} 微秒，伙伴等待时完成于 {row.span_ns/1000:.3f} 微秒。下图只画跨叶折半的五轮。

{fig}

伙伴等待下，第二轮最早在 {second.start_ns/1000:.3f} 微秒开始，首轮最后一次确认要到 {first.end_ns/1000:.3f} 微秒。整次操作中，{row.early} 对交换比上一轮的全网结束更早启动。两轮可重叠，逐轮跨度的和已不能用作全程完成时间。

## 只减少等待能解释多少

保留全局模拟中每对从启动至最后确认的实测时长，按伙伴依赖依次计算新的开始和结束时刻，得到 H。再与实际更改同步规则后的 P 对照。下表为 12 个布局的微秒均值。

{tab}

**G − H** 是假设每对传输时长固定时可省的等待。**P − H** 反映真实仿真中时序改变后各对传输时长的变化对全程的净影响。H 只用于事后分解，不能当作耗时下界，也未用于选择排列。无法仅据此定位一次具体的拥塞事件。

[14 轮时钟](../results/diversity/pair_example.csv)　·　[分解结果](../results/diversity/pair_clocks.csv)　·　[检查方法](../docs/pair_protocol.md)
""",'dense')


def pages(book):
    local,contrasts,clocks=checked()
    results=contrasts.set_index(['suite','count','base','target'])
    rows=[]
    for tag,c,base,target,label in [
            ('confirm',16,'plain','best','择序对原序'),
            ('confirm',16,'kitor','best','择序对近邻'),
            ('confirm',24,'best','auto','换位对择序'),
            ('confirm',32,'best','auto','换位对择序'),
            ('control',32,'best','auto','换位对择序'),
            ('control',32,'eight','auto','换位对随机¹'),
            ('large',64,'kitor','best','择序对近邻'),
            ('large',128,'best','auto','换位对择序'),
            ('large',128,'eight','auto','换位对随机¹')]:
        r=results.loc[tag,c,base,target]
        scale=1024 if tag=='large' else 128
        rows.append([f'{scale} / {c}',label,int(r.n),f'{r.global_mean:.2f}',f'{r.pair_mean:.2f}',
                     f'[{r.pair_low:.2f}, {r.pair_high:.2f}]',
                     f'{int(r.pair_wins)}/{int(r.pair_ties)}/{int(r.pair_losses)}'])
    tab=grid(['端点 / 慢叶','比较','布局','全局','伙伴','伙伴 95% 区间','胜/平/负'],rows)
    book.page('同步范围   /   移除全局轮屏障','只等下一对伙伴就绪，排列还有用吗',f"""
原模型每轮都要等最慢的一条队列对，可能高估消除单个瓶颈的收益。改为两个新伙伴各自完成上一轮的收发后，立刻启动本轮的双向交换。不同端点可以处于不同的轮次，原来选出的通信计划保持不变。

## 在每种同步规则内部比较两种排列

{tab}

*表中降幅与区间单位为百分比，正值表示前者更快。胜平负仅对应伙伴同步。¹ 同类内随机八次择优。128 端点有两批全体降速布局，先用 12 个确认布局，再用 16 个补充布局。1,024 端点只有 4 个布局，区间仅供描述。*

半数机架降速的 128 端点组，减少全局等待后，原序也能提早释放部分传输，择序对原序的优势收窄。全体降速时，分片换位相对统一择序仍有收益。相对同类随机择优的优势较小，16 个补充布局中有 3 个更慢。

## 如何排除其他输入变化

3 次全局复跑的六份输入输出逐字节匹配。随后在 280 条配对记录上逐项核对路径、源端口、消息和各端点的释放时钟，覆盖 221 组不同输入，复用先前的布局，不增加独立样本量。每次用局部实测时长按依赖递推，末次确认均已逐纳秒还原。

这个模型假定双方即时得知对端完成，不含真实握手和计算延迟。它检验的是同步范围变化，仍以完整双向交换为释放单位，未模拟 NCCL 内核中的子块流水。

[固定方案](../docs/pair_protocol.md)　·　[全部布局](../results/diversity/pair.csv)　·　[配对降幅](../results/diversity/pair_contrasts.csv)
""",'dense')
    trace_page(book,local,clocks)
