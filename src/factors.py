"""Paired 2×2 contrasts for progress, clipping, and the impact on active flows."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .evaluate import load,resampling
from .interaction import METRICS
from .receipts import match,read,select
from .review import grid,percent
from .study import ROOT,write_csv

OUTPUT=ROOT/'results/factors.csv'
SCORES=('self','socialcap','social')
MODES=('rack','joint')


def _validate(block,policies,seeds):
    """Every seed contributes all corners of one case using one demand list."""
    if (len(seeds)<2 or set(block.seed)!=seeds or block.seed.isna().any()
            or set(block.policy)!=set(policies) or len(block)!=len(seeds)*len(policies)
            or block.duplicated(['seed','policy']).any()
            or block['case'].nunique()!=1 or block['case'].isna().any()):
        raise ValueError('incomplete or duplicated factorial cells')
    inputs=['n','bytes','input_sha']
    if block[inputs].isna().any().any() or (block.groupby('seed')[inputs].nunique()!=1).any().any():
        raise ValueError('unpaired input')
    values=block[[*METRICS,'n','bytes']].to_numpy(float)
    if not np.isfinite(values).all() or values.min()<=0:
        raise ValueError('invalid observation')


def _square(block,group,mechanism,corners,labels):
    """Order cells 00, 01, 10, 11. Positive means less time or more saving."""
    # Compare both rows, then both columns. The interaction compares row gains.
    edges=((0,1),(2,3),(0,2),(1,3))
    for metric in METRICS:
        t=block.pivot(index='seed',columns='policy',values=metric).sort_index()
        cells=t[list(corners)].to_numpy(float).T
        # The same seed indices apply to all four cells, including each ratio.
        ids=resampling(len(t))
        effects=[cells[left]-cells[right] for left,right in edges]
        effects.append(effects[1]-effects[0])
        for i,(name,delta) in enumerate(zip((*labels,'interaction'),effects,strict=True)):
            lo,hi=np.quantile(delta[ids].mean(axis=1),[.025,.975])
            row=dict(group=group,mechanism=mechanism,choices=int(block.choices.iloc[0]),
                     metric=metric,contrast=name,pairs=len(delta),saving_us=delta.mean(),
                     ci_low=lo,ci_high=hi,wins=int((delta>0).sum()),ties=int((delta==0).sum()))
            if name!='interaction':
                left,right=edges[i]
                x,y=cells[left],cells[right]
                rate=100*(1-y[ids].sum(axis=1)/x[ids].sum(axis=1))
                low,high=np.quantile(rate,[.025,.975])
                row.update(baseline=corners[left],new=corners[right],gain_pct=100*(1-y.sum()/x.sum()),
                           gain_ci_low=low,gain_ci_high=high)
            yield row


def primary_effects(df):
    """Post hoc. The four offers in the input never change the fixed first receiver."""
    corners=('work','reswork','cap','rescap')
    block=df[df.policy.isin(corners)]
    _validate(block,corners,set(df.seed))
    if set(block.choices)!={4}:raise ValueError('unexpected primary candidate set')
    labels=('progress_without_cap','progress_with_cap','cap_without_progress','cap_with_progress')
    return pd.DataFrame(_square(block,'primary','clipping',corners,labels))


def _check_receipts(block,records):
    # Summary input_sha hashes traffic alone. Receipts also hash the topology
    # and configuration, so compare these hashes within, never across, sources.
    case=block['case'].iloc[0]
    single=block.choices.iloc[0]==1
    cols=[c for c in block if c not in ('policy','elapsed_s') and not c.startswith('schedule_')]
    for seed,rows in block.groupby('seed'):
        refs={p:select(records,f'factorial/v{case}-s{seed}-{p}') for p in rows.policy}
        if (len({r['input_sha'] for r in refs.values()})!=1
                or any(int(r[k])!=rows[k].iloc[0] for k in ('n','bytes') for r in refs.values())):
            raise ValueError('unpaired receipt input or totals')
        if single:
            data=rows.set_index('policy')
            for score in SCORES:
                a,b=[mode+'+'+score for mode in MODES]
                if not data.loc[a,cols].equals(data.loc[b,cols]):
                    raise ValueError(f'single-candidate summary mismatch for {seed} {score}')
                match(refs[a],refs[b])


def joint_effects(df,records):
    """Held-out 2×2 contrasts. The social cells are shared by both questions."""
    if (set(df.choices)!={1,4} or df['case'].nunique()!=2 or len(records)!=len(df)):
        raise ValueError('incomplete candidate groups or receipts')
    policies=[mode+'+'+s for mode in MODES for s in SCORES]
    blocks=list(df.groupby('choices'))
    for _,block in blocks:
        _validate(block,policies,set(df.seed))
        _check_receipts(block,records)
    rows=[]
    for _,block in blocks:
        for mechanism,reference in [('external','self'),('progress','socialcap')]:
            corners=[mode+'+'+s for s in (reference,'social') for mode in MODES]
            labels=('joint_at_'+reference,'joint_at_social',mechanism+'_at_rack',mechanism+'_at_joint')
            rows.extend(_square(block,'factorial',mechanism,corners,labels))
    out=pd.DataFrame(rows)
    null=out[(out.choices==1)&(out.contrast=='interaction')]
    if (null[['saving_us','ci_low','ci_high','wins']]!=0).any().any() or (null.ties!=null.pairs).any():
        raise ValueError('nonzero single-candidate interaction')
    return out


def compute():
    a=primary_effects(load('primary'))
    b=joint_effects(load('factorial'),read('factorial'))
    return pd.concat([a,b],ignore_index=True)


def verify():
    """Recompute the entire published table, without reading simulator directories."""
    df=compute()
    pd.testing.assert_frame_equal(df,pd.read_csv(OUTPUT),rtol=1e-10,atol=1e-10)
    return df


def page(book):
    from .synthesis import us
    df=verify()
    t=df[(df.metric=='mean_us')&(df.choices==4)].set_index(['mechanism','contrast'],verify_integrity=True)
    def interval(r):
        return f'{us(r.saving_us)} [{us(r.ci_low)}, {us(r.ci_high)}]'
    def positive(r):
        return f'{int(r.wins)}/{int(r.pairs)}'
    def finding(r):
        if r.ci_low>0:return '联合选择的节省量增加'
        if r.ci_high<0:return '联合选择的节省量减少'
        return '区间包含零，无法确定交互方向'
    a=[]
    for label,key in [('不截断','progress_without_cap'),('截断','progress_with_cap')]:
        r=t.loc['clipping',key]
        a.append([label,r.baseline+' → '+r.new,interval(r),percent(r.gain_pct,2),positive(r)])
    j=t.loc['clipping','interaction']
    raw=t.loc['clipping','progress_without_cap']
    baseline=('未截断时，区间包含零，单独使用进度估计的收益不确定'
              if raw.ci_low<=0<=raw.ci_high else '未截断时，单独使用进度估计的区间未包含零')
    b=[]
    for label,mechanism,ref in [('计入旧流','external','self'),('估计进度','progress','socialcap')]:
        block=t.loc[mechanism]
        r=block.loc['interaction']
        b.append([label,ref,us(block.loc['joint_at_'+ref].saving_us),
                  us(block.loc['joint_at_social'].saving_us),interval(r),positive(r)])
    external=t.loc['external','interaction']
    progress=t.loc['progress','interaction']
    book.page('机制检验　/　配对差分','何时能从进度估计和联合选择中多获益',f"""
以下比较平均 FCT。节省量为对照减新方法，单位 μs。方括号内为按种子配对重采样 20,000 次的 95% 区间。正差列给出节省量或交互为正的种子数。

### 固定接收端时，按新流大小截断是否改变进度估计的价值

主组的事后分析沿用 12 个种子，每次 1,536 个请求。锁定第一候选，仅对中间两段链路评分。每行从旧流原始大小切换到估计剩余量。

{grid(['条件','策略变化','进度估计节省量及区间','降幅','正差'],a)}

截断后减截断前，进度估计多节省 **{interval(j)} μs**，正差为 {positive(j)}。{baseline}。交互已包含在两项同时开启的收益中。

### 相同四段评分范围内，什么会改变联合选端选路的价值

另用 12 个新种子，每次 1,024 个请求。给定相同四个候选，rack 先按接收网卡、机架流数选端再选路，joint 枚举端点和路径。联合节省量 D 为 rack 减 joint，交互为 social 的 D 减参照 D。

{grid(['改动','参照评分','参照 D','social D','D 之差及区间','正差'],b)}

**计入旧流**（self → social）保留进度与截断，增加按流去重的旧流延迟。{finding(external)}。**估计进度**（socialcap → social）保留截断与去重，只将原始大小改为剩余量。{finding(progress)}。两项共用 social，同一批请求只计一次。

单候选复用这 12 个种子，三对策略的汇总指标、QP 与 PFC 摘要分别相同，交互均为零。两项差分只评价相对于上述计数选端规则的增益变化。[完整对照及 P95、P99](../results/factors.csv)
""",'dense')


if __name__=='__main__':
    data=compute()
    write_csv(OUTPUT,data.astype(object).where(data.notna(),None).to_dict('records'))
    stats=verify().query("metric=='mean_us' and contrast=='interaction'")
    print(stats.dropna(axis=1,how='all').to_string(index=False))
