"""Compare the same transfer sequence at different synchronization scopes."""
import pandas as pd
from .pair import reference_path,BASE,OUT,sha,read
from .study import write_csv

EXAMPLE=OUT/'pair_example.csv'


def selected(local):
    row,=local[(local.suite=='confirm')&(local.seed==8302)&(local['count']==32)&
               (local.mapping=='auto')].itertuples()
    return row


def raw_example(local):
    ref=selected(local)
    old=reference_path('confirm',32,8302,'auto')
    source=BASE/'pair'/old.name
    if sha(source/'flows.csv')!=ref.clock_sha:raise ValueError('unmatched timing')
    data=[]
    for mode,folder,checksum in [('global',old,ref.global_fct_sha),('pair',source,ref.fct_sha)]:
        if sha(folder/'fct.txt')!=checksum:raise ValueError('unmatched completions')
        previous=0
        for step,block in pd.DataFrame(read(folder)).groupby('step'):
            early=block[block.ready_ns<previous]
            previous=int(block.finish_ns.max())
            data.append(dict(scope=mode,step=step,qps=len(block),
                             start_ns=int(block.ready_ns.min()),last_start_ns=int(block.ready_ns.max()),
                             end_ns=previous,early_bytes=int(early.bytes.sum()),early=early.src.nunique()//2))
    return pd.DataFrame(data)


def check(frame,ref,original):
    if len(frame)!=28 or frame.isna().any().any():raise ValueError('incomplete timing table')
    for scope,end in (('global',ref.global_ns),('pair',ref.span_ns)):
        g=frame[frame.scope==scope]
        if (list(g.step)!=list(range(14)) or g.end_ns.iloc[-1]!=end or g.qps.sum()!=ref.qps
            or g.early_bytes.sum()!=(ref.early_bytes if scope=='pair' else 0)
            or g.early.sum()!=(ref.early if scope=='pair' else 0)):
            raise ValueError('inconsistent timing totals')
        last=0
        for r,b in zip(g.itertuples(),original.itertuples(),strict=True):
            if (not 0<=r.start_ns<=r.last_start_ns==last<r.end_ns
                or bool(r.early)!=bool(r.early_bytes) or bool(r.early)!=(r.start_ns<last)
                or not 0<=r.early<64 or b.step!=r.step or r.qps!=b.qps
                or r.early_bytes!=r.early*(b.total//64)
                or scope=='global' and (r.early or r.end_ns-last!=b.span_ns)):
                raise ValueError('inconsistent release window')
            last=r.end_ns


def example(local,write=False,raw=False):
    table=raw_example(local) if raw or write else pd.read_csv(EXAMPLE)
    base=pd.read_csv(OUT/'portfolio_examples.csv')
    base=base[(base.mapping=='auto')&(base['count']==32)].sort_values('step')
    check(table,selected(local),base)
    if write:write_csv(EXAMPLE,table.to_dict('records'))
    pd.testing.assert_frame_equal(table,pd.read_csv(EXAMPLE),check_exact=True)
    return table
