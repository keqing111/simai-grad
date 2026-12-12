"""Recalculate the schedule transfer results before adding the chapter to the book."""
import pandas as pd
from .graphics import Svg,TEAL,ORANGE,NAVY,MUTED
from .mccl import OUT
from .mccl_tables import tables
from .rails import analyze
from . import rail_fct
from .review import grid


def brief(data):
    summary={}
    for name in ('ag','a2a'):
        sample=data[(data.service=='LIFO')&(data.collective==name)]
        if len(sample)!=7 or set(sample.rail)!=set(range(1,8)):
            raise ValueError('expected all seven possible moves')
        x,y,z=sample.healthy_ns,sample.stale_ns,sample.remapped_ns
        summary[name]=dict(old_us=x.mean()/1000,stale_us=y.mean()/1000,new_us=z.mean()/1000,
                           gain=100*(1-z/y).mean(),over_healthy=100*(1-z/x).mean(),
                           wins=int((z<y).sum()),worst_ppm=float((sample.ratio_to_native_location-1).abs().max()*1e6))
    return summary


def diagram(results):
    s=Svg(264,'单条跨机链路降速时，健康计划、错位计划和重标记计划的模拟耗时')
    for n,(op,label) in enumerate([('ag','AllGather'),('a2a','AllToAll')]):
        x=n*500
        s.box(x+6,2,486,260,'#f2f6f8',12)
        s.label(x+24,43,label,NAVY,28,bold=True)
        s.label(x+466,42,'均值 / ms',MUTED,19,'end')
        values=results[op]
        high=max(values[k] for k in ('old_us','stale_us','new_us'))
        for i,(key,name,c) in enumerate([('old_us','健康计划',NAVY),('stale_us','错位计划',ORANGE),
                                        ('new_us','重标记',TEAL)]):
            y=76+i*62
            width=values[key]*222/high
            s.label(x+24,y+21,name,c,21,bold=True)
            s.box(x+126,y,width,26,c,3)
            s.label(x+464,y+21,f'{values[key]/1000:.3f}',c,22,'end',True)
    return s.end()


def compute():
    master=tables()
    for name,data in master.items():
        pd.testing.assert_frame_equal(data,pd.read_csv(OUT/f'{name}.csv'),rtol=1e-12,atol=1e-12)
    pairs=analyze(*[pd.read_csv(OUT/f'{name}.csv') for name in ('rails','transfer','mccl')])
    pd.testing.assert_frame_equal(pairs,pd.read_csv(OUT/'rail_pairs.csv'),rtol=1e-12,atol=1e-12)
    audit=rail_fct.read(rail_fct.TABLE)
    rail_fct.verify(audit,rail_fct.index_tables(*(rail_fct.read(OUT/f'{name}.csv')
                                               for name in ('mccl','transfer','rails'))))
    if rail_fct.markdown(audit)!=rail_fct.DOC.read_text():
        raise ValueError('FCT evidence changed')
    return master,pairs


def pages(book):
    master,pairs=compute()
    matches=[]
    for name in ('equiv','single','mccl','e2e'):
        a=pd.read_csv(OUT/f'{name}.csv')
        matches.append(int((a.delta_ns==0).sum()))
    e=master['batches']
    times=[[r.failure_type,f'{r.transformer_ns/1e6:.3f}',f'{r.grad_ns/1e6:.3f}',
            f'{r.batch_ns/1e9:.3f}',f'{r.slowdown:.3f}'] for r in e.itertuples()]
    ag=master['plans'].query("failure_type=='failure_2'").set_index('collective')
    g=master['placement']
    identical=int((g.fifo_ns==g.lifo_ns).sum())
    book.page('独立复现   /   作者发布的仿真程序','在另一套网络上核对已发布的集合计划',f"""
[MCCL 论文](https://doi.org/10.1145/3856969)公开了 [SimAI 分支与预生成的 XML 计划](https://github.com/NetMeasurements-Team/SimAI/tree/3808dd2e0a2dc9d17b4e22a2cad5653061419102)。独立构建这个分支，重放四组仿真。按每次结束时刻逐纳秒比较，有 **{sum(matches)} / 78** 次和作者参考结果相同。未取得计划求解器和真实设备原型。

| 组别 | 匹配 / 运行 | 检验目标 |
|---|---|---|
| E1 | {matches[0]} / 32 | 关闭分块流水，16 对原生与 XML 运行结果一致 |
| E2 | {matches[1]} / 16 | 恢复流水，检查操作大小和链路状态 |
| E3 | {matches[2]} / 22 | 同一拓扑下，健康计划与针对降速生成的计划 |
| E4 | {matches[3]} / 8 | 计算一个流水段中 Transformer 和梯度两个片段的时间 |

## 首先核对故障优化

E3 为双机各 8 卡。两台机器上编号相同的 GPU 通过一条专属跨机路径通信。以 0 号上联从 400 降至 50 Gbit/s 为例，按故障重新生成的计划相对健康计划，AllGather 缩短 {ag.loc['ag','gain_over_healthy_plan_pct']:.2f}%，AllToAll 缩短 {ag.loc['a2a','gain_over_healthy_plan_pct']:.2f}%。单集合名义输入 2 GiB。健康计划 AllGather 的块长整除共少 48 字节。新增 18 次交叉回放，将 FIFO 和 LIFO 对调后，12 对中有 {identical} 对时间一致。

## 训练负载另作对照

{grid(['状态','Transformer / ms','梯度 / ms','批次估计 / s','相对健康倍数'],times)}

E4 在 128 个模拟 GPU 上用 NCCL 等效计划运行，按作者公式将 Transformer 片段乘 384 后加梯度片段。只核对故障影响，没有 MCCL 训练加速对照。Fail1 降低机内速率，Fail2 降低跨机上联速率，Fail3 同时改变两段速率和时延。

[全部参考值及版本](../docs/mccl_plan.md)　·　[原始结果对照](../docs/mccl.md)　·　[批次计算](../results/mccl/batches.csv)
""",'dense')
    res=brief(pairs)
    pic=book.figure('rail-remap',diagram(res),
        '沿用同一跨机拓扑，逐一枚举 1 至 7 号出口降速。两图分别按本集合的最大均值定标，条长只能在同一图内比较。')
    tab=grid(['集合','对错位计划降幅','对健康计划降幅','胜出¹','最大偏差²'],
             [[label,f"{res[op]['gain']:.2f}%",f"{res[op]['over_healthy']:.2f}%",
               f"{res[op]['wins']}/7",f"{res[op]['worst_ppm']/1e4:.3f}%"]
              for op,label in [('ag','AllGather'),('a2a','AllToAll')]])
    book.page('计划复用   /   在作者版 SimAI 中替换通信角色','慢链路换了位置，原计划能否继续用',f"""
固定原来为 0 号出口设计的计划，只将故障移动到 1 号出口。AllGather 时间从 5.525 升到 44.513 毫秒，AllToAll 从 24.445 升到 197.083 毫秒。检查 XML 可以发现，1 号出口各自承担原本给 0 号出口分配的 8 倍和 9 倍跨机字节量。

## 用对称性修改计划

当第 k 条上联降速，在两台机器上同时交换第 0 和第 k 个 GPU 的通信角色。同步修改发送端、接收端与分块偏移，保持原有数据归属。静态验证依赖顺序、分块来源、输出完整性和跨机发送负荷。三种计划共用同一个物理降速拓扑。整个过程不调用原论文求解器。

{pic}

{tab}

*¹ 统计重标记相对错位的胜出数。² 与 0 号故障、原始匹配计划的时间相比，七个位置中最大的绝对相对偏差。平均降幅按各位置先计算再求均值，只用 LIFO。*

## 可以复用的前提

在这个对称网络里，故障位置可映回已知计划。未测不对称网络、多个链路同时变化或运行中检测与切换的代价。

[34 份消息日志](../docs/rail_fct.md)中，最后确认均与全网结束时刻一致。位置 4 的错位 AllGather 在 0 号进程报告后还有 2,792 条确认，间隔 37.997 毫秒。只取该进程的结束时刻会漏计等待。

[重标记语义](../docs/rail_xml.md)　·　[40 次扩展实验](../docs/rails_protocol.md)　·　[逐位置对照](../results/mccl/rail_pairs.csv)
""",'dense')
