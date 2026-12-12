"""Recalculate MCCL schedule, placement, service and 128-rank results from small CSVs."""
from itertools import product
from pathlib import Path
import argparse
import pandas as pd
from .mccl import OUT,AUTHORS,variants
from .study import write_csv

FAIL=('no_failure','failure_1','failure_2','failure_3')
PLANS=('nccl','mccl_noreopt','mccl_reopt')
OPS=('ag','a2a')
RAILS=('rail0','rail1')


def keyed(d,fields,expected):
    if (len(d)!=len(expected) or (d.observed_ns<=0).any() or d.observed_ns.isna().any()
        or set(d[fields].itertuples(index=False,name=None))!=expected):
        raise ValueError('incomplete or repeated key')
    return d.set_index(fields).observed_ns.to_dict()


def service_pairs(mccl,transfer):
    """Construct a fully crossed 2 x 2 x 3 x 2 table without duplicating E3 observations."""
    original=mccl[mccl.failure_type=='failure_2']
    authors=keyed(original,['workload','algorithm'],{(o+'-2147483648_bytes',a) for o,a in product(OPS,PLANS)})
    more=keyed(transfer,['collective','placement','variant','plan'],{x[:4] for x in variants()})
    def service(alg,mode):
        return 'FIFO' if (alg=='nccl')==(mode=='paper') else 'LIFO'
    if any(service(r.plan,r.variant)!=r.service for r in transfer.itertuples()):raise ValueError('bad policy')
    records=[]
    for op,alg in product(OPS,PLANS):
        target=authors[op+'-2147483648_bytes',alg]
        for rail in RAILS:
            normal=target if rail=='rail0' else more[op,rail,'paper',alg]
            swap=more[op,rail,'cross',alg]
            f,l=(normal,swap) if service(alg,'paper')=='FIFO' else (swap,normal)
            records.append(dict(collective=op,placement=rail,plan=alg,paper_service=service(alg,'paper'),
                                paper_ns=normal,fifo_ns=f,lifo_ns=l,location_ratio=normal/target,
                                lifo_gain_pct=100*(1-l/f)))
    return pd.DataFrame(records)


def batches(d):
    labels=['DeepSeek671B-'+p for p in ('transformer','grad')]
    if set(d.algorithm)!={'nccl'}:raise ValueError('incorrect E4 plan')
    times=keyed(d,['workload','failure_type'],set(product(labels,FAIL)))
    result=[]
    for mode in FAIL:
        t,g=[times[x,mode] for x in labels]
        value=t*384+g
        result.append(dict(failure_type=mode,transformer_ns=t,grad_ns=g,batch_ns=value,
                           slowdown=value/result[0]['batch_ns'] if result else 1.))
    return pd.DataFrame(result)


def validate(name,d):
    label,n=AUTHORS[name]
    if (len(d)!=n or set(d.stage)!={label} or d.binary_sha.nunique()!=1
        or not (d.observed_ns-d.artifact_ns==d.delta_ns).all() or (d.artifact_ns<=0).any()
        or not d.run_log_sha.str.fullmatch('[0-9a-f]{64}').all()):raise ValueError('missing results')
    if name in ('equiv','single'):
        names=[f'{op}-{size}_bytes' for op,size in product(OPS,[1<<28,1<<30])]
        kinds=('nccl','simai_native') if name=='equiv' else ('nccl',)
        t=keyed(d,['workload','failure_type','algorithm'],set(product(names,FAIL,kinds)))
        if name=='equiv' and any(t[x,f,'nccl']!=t[x,f,'simai_native'] for x,f in product(names,FAIL)):
            raise ValueError('native != XML')
    elif name=='mccl':
        expected={(op+'-2147483648_bytes',f,a) for op,f,a in product(OPS,FAIL,PLANS)
                  if (f,a)!=('no_failure','mccl_reopt')}
        keyed(d,['workload','failure_type','algorithm'],expected)
    elif name=='e2e':batches(d)


def effects(d):
    results=[]
    for (name,f),g in d.groupby(['workload','failure_type'],sort=False):
        t=g.set_index('algorithm').observed_ns.to_dict()
        base=t['nccl']
        old=t['mccl_noreopt']
        new=t.get('mccl_reopt',old)
        results.append(dict(collective=name.split('-')[0],failure_type=f,nccl_ns=base,
                            original_ns=old,selected_ns=new,has_new_plan=int(f!='no_failure'),
                            gain_over_nccl_pct=100*(1-new/base),speedup_over_nccl=base/new,
                            gain_over_healthy_plan_pct=100*(1-new/old)))
    return pd.DataFrame(results)


def tables():
    data={}
    for name in AUTHORS:
        d=pd.read_csv(OUT/f'{name}.csv')
        validate(name,d)
        print(name,len(d),'identical',int((d.delta_ns==0).sum()),'max difference',int(d.delta_ns.abs().max()))
        data[name]=d
    t=pd.read_csv(OUT/'transfer.csv')
    if (len({*t.binary_sha,*(v.binary_sha.iloc[0] for v in data.values())})!=1
            or t.groupby('placement').topo_sha.nunique().max()!=1 or t.topo_sha.nunique()!=2
            or t.groupby(['plan','variant']).system_sha.nunique().max()!=1
            or t.groupby('collective').workload_sha.nunique().max()!=1):
        raise ValueError('mixed inputs or binary')
    return {'placement':service_pairs(data['mccl'],t),'batches':batches(data['e2e']),
            'plans':effects(data['mccl'])}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    for name,d in tables().items():
        file=OUT/f'{name}.csv'
        if args.write:write_csv(file,d.to_dict('records'))
        pd.testing.assert_frame_equal(d,pd.read_csv(file),rtol=1e-12,atol=1e-12)
        print(d.round(4).to_string(index=False))
