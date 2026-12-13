"""Render an offline, dependency-free explorer from complete, paired result tables."""
from __future__ import annotations
import argparse,base64,json
import pandas as pd
from .evaluate import groups,load,ROOT,resampling

TITLES={
 'primary':'主实验 · 64 端点','unscaled64':'原尺寸 · 64 端点','unscaled16':'原尺寸 · 16 端点',
 'largefull':'原尺寸 · 1,024 端点','paper':'ARK 论文条件复现','scale':'规模 · 16 至 1,024','scale2k':'扩展拓扑 · 2,048',
 'match16':'配对缩放 · 16 端点','match64':'配对缩放 · 64 端点','match1024':'配对缩放 · 1,024 端点',
 'fair':'短流检验 · 相对延迟',
 'factorial':'机制复验 · 四段资源评分',
 'release16':'ARK 释放规则 · 缩放','releasefull':'ARK 释放规则 · 原尺寸',
 'load':'负载变化','shape':'热点和突发','choices':'可选接收端数量',
 'fabric':'拓扑与拥塞控制','timing':'控制面开销','natural':'公开轨迹 · 原尺寸',
 'timestamp':'公开轨迹 · 到达形状','mixedcache':'公开轨迹 · 前缀与排队',
 'cache_ties':'公开轨迹 · 最少字节并列',
 'mixed':'共网 · 训练与 KV 迁移','neighbors':'补充 · BWR 与确认反馈',
 'pilot_ark':'ARK 缩放预实验','dev':'开发筛选 · 非确认性'
}
SHAPES={'uniform':'均匀','hot':'热点','burst':'同步突发','conversation':'对话',
        'toolagent':'工具调用','synthetic':'合成轨迹'}
COST=['mean_us','p95_us','p99_us','bytes','mean_total_us','p95_total_us']


def describe(tag,i,r):
    if tag in ('paper','pilot_ark'):
        return f"{int(i)} QPS · {int(r['n']):,} 请求", (
            '8 个预填充端、8 个解码端、4 脊。' +
            ('单一随机种子，只能检查趋势。' if tag=='paper' else '请求率为缩放前的等效率。'))
    if tag=='mixed':
        jobs=int(r['jobs'])
        name='无背景' if not jobs else str(jobs)+' 个作业 · '+('可见' if r['visibility']=='known' else '不可见')
        return name,('每叶 6 个推理端和 2 个训练端。背景为 8 个参与者的 AllReduce 作业。'
                     'FCT 和发送量只计 KV 流。训练 JCT 按所有迭代完成计，训练路径固定为 ECMP。')
    shape=SHAPES[r['shape']]
    if r['shape']=='burst':shape+=f" · 每批 {r['burst']} 条"
    if tag=='fabric':
        name=['上联降速','16 端点每叶 · 8 脊','8 脊','2 脊','传播 2 μs','400 Gbit/s',
              '净荷 4096 B','HPCC','DCTCP'][i]
    elif tag=='timing':
        name=f"发放 {r['control_ns']/1e3:g} · 反馈 {r['lag_ns']/1e3:g} · 服务 {r['service_ns']/1e3:g} μs"
    elif tag in ('natural','timestamp'):
        name=shape+' · '+('时间桶内打散' if r['jitter'] else '保留时间形状')
    elif tag=='cache_ties':
        name=f"{shape} · {r['cache_blocks']} 块 · 无计算代价"
    elif tag=='mixedcache':
        name=f"{shape} · {r['cache_blocks']} 块 · "+('含假设计算代价' if r['penalty'] else '无计算代价')
    elif tag in ('scale','scale2k'):
        name=f"{int(r['hosts']):,} 端点 · {int(r['n']):,} 请求"
    elif tag in ('choices','factorial'):
        name=f"{int(r['choices'])} 个候选接收端"
    else:name=shape+' · '+(f"{r['qps']:g} QPS" if r['qps'] else f"负载 {r['load']:.2f}")
    note=(f"{int(r['hosts']):,} 端点，每叶 {int(r['per_leaf'])} 个，{int(r['spines'])} 脊。"
          f"每批实验 {int(r['n']):,} 条请求，{int(r['choices'])} 个候选接收端。")
    if tag=='timing':note+='三项时间依次为决策至网卡、完成反馈和单控制器服务时间。'
    if tag=='natural':note+='配对单位为不同时间窗口及端点种子。'
    if tag.startswith('release'):note+='ark 由持有者释放，ark_literal 由任一完成释放，ark_live 按物理占用。原尺寸组复用相同种子的两个原始对照。'
    if tag.startswith('match'):note+='与对应原尺寸组逐条配对，字节数和到达时刻同除 128。'
    if tag=='fair':note+='事后假设，使用新种子。fair 将已有流延迟按新旧请求原始大小之比加权。'
    if tag=='factorial':note+='各策略均按相同四段资源评分。self 只看自身，socialcap 不估计进度，social 同时估计进度并计入旧流影响。'
    if tag=='neighbors':note+='事后对照。后缀 _ack 允许调度器直接读取发送端确认进度。其余算法只用接纳与完成事件。'
    if tag=='timestamp':note+='到达间隔经过统一缩放，目标负载 0.65。'
    if tag=='mixedcache':note+='不同选择的实际传输量可变。额外代价来自假设的排队和首步时间。'
    if tag=='cache_ties':
        note+='事后补充的 24 次仿真复用前缀组的六个种子。minbytes 只保留并列最省流量的候选，joint 保留全部四个候选。'
    if r['shape']=='hot':note+='首选接收端有 62.5% 的概率落在前四分之一节点。'
    if r['load']>=1 or (r['shape']=='hot' and r['load']>=.4):note+='可能超载，仅解释有限窗口。'
    return name,note


def panels(tag,frame):
    panels=[]
    by='qps' if tag in ('paper','pilot_ark') else 'case'
    for idx,f in frame.groupby(by):
        if f.duplicated(['seed','policy']).any():raise ValueError('duplicate results')
        keys=['input_sha','n']+([] if tag in ('mixedcache','cache_ties') else ['bytes'])
        if (f.groupby('seed')[keys].nunique()!=1).any().any():raise ValueError('trial mismatch')
        seeds=sorted(map(int,f.seed.unique()))
        methods={}
        cols=COST if tag=='mixedcache' else COST[:4]
        if tag=='mixed' and f.iloc[0].jobs:
            cols=COST[:4]+['train_jct_us','train_max_us']
        for name,t in f.groupby('policy'):
            if sorted(t.seed)!=seeds:raise ValueError('missing trial')
            methods[name]=[[int(v) if k=='bytes' else round(float(v),6) for k,v in zip(cols,row)]
                           for row in t.sort_values('seed')[cols].itertuples(index=False,name=None)]
        cfg=f.iloc[0].to_dict()
        name,note=describe(tag,int(idx),cfg)
        panels.append(dict(tag=tag,group=TITLES[tag],name=name,note=note,scale=int(cfg['scale']),
                           seeds=seeds,data=methods))
    return panels


def draws(counts):
    """Store the exact paired-bootstrap indices in four bits per draw."""
    result={}
    for n in sorted(set(counts)):
        if not 1<=n<=16:raise ValueError('unsupported seed count')
        if n==1:continue
        a=resampling(n).astype('uint8').reshape(-1)
        result[n]=base64.b64encode((a[::2]<<4)|a[1::2]).decode('ascii')
    return result


def render(data,path):
    template=(ROOT/'tools/explorer.html').read_text()
    packed=draws([len(p['seeds']) for p in data])
    template=template.replace('__BOOTSTRAP__',json.dumps(packed,separators=(',',':')))
    serial=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(template.replace('__PANEL_DATA__',serial.replace('<','\\u003c')))


def collect(tags):
    data=[]
    for tag in tags:
        if tag=='dev':df=pd.concat([load('discover'),load('refine')])
        elif tag in ('paper','pilot_ark'):df=pd.read_csv(ROOT/'results'/f'{tag}.csv')
        elif tag=='releasefull':
            from .release import combined
            df=combined()
        elif tag=='cache_ties':
            from .cache_ties import paired,DATA
            df=paired(load('mixedcache'),pd.read_csv(DATA))
        elif tag=='mixed':
            from . import mixed
            from .extras import check_keys
            df=pd.read_csv(ROOT/'results/mixed.csv')
            check_keys(df,mixed.items())
            df=df[df.shift_ns==0]
        else:df=load(tag)
        data.extend(panels(tag,df))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',choices=sorted(TITLES),default=list(TITLES))
    p.add_argument('--name',default='explorer.html')
    args=p.parse_args()
    data=collect(args.tags)
    path=ROOT/'reports'/args.name
    render(data,path)
    print(len(data),'scenarios',path.stat().st_size,'bytes')
