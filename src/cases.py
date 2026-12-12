"""Visualize the choices available at a measured decision, without predicting new packet outcomes."""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
import pandas as pd
from .diagnostics import replay,score
from .study import ROOT,write_csv
from . import step

alternatives_table=ROOT/'results/alternatives.csv'
segments=('tx','up','down','rx')


def alternatives(state,t,src,candidates,d,k,method,spines):
    """Show path-wise load and shared-flow effects, only as visible at admission."""
    if method not in ('rescap','joint+social'):raise ValueError('not an intervention')
    joint=method=='joint+social'
    out=[]
    for idx,(dest,size,penalty) in enumerate(candidates):
        if not joint and d!=dest:continue
        if penalty:raise ValueError('only ideal control examples')
        for spine in range(spines):
            path=state.path(src,dest,spine)
            info=dict(candidate=idx,dst=dest,path=spine,control=int((dest,spine)==(d,k)))
            left={i:state.remaining(i,t) for e in path for i in state.owners[e]}
            direct,others=score(state,path,size,method,left)
            affected=defaultdict(list)
            for name,e in zip(segments,path):
                rate=state.rate[e]
                waits={i:8*min(left[i],size)/rate for i in state.owners[e]}
                for i,delay in waits.items():affected[i].append(delay)
                info[name+'_n']=len(waits)
                info[name+'_ns']=8*size/rate+sum(waits.values())
            own=max(info[x+'_ns'] for x in (segments if joint else segments[1:3]))
            old=sum(max(x) for x in affected.values())
            if not isclose(direct,own) or not isclose(others,old if joint else 0.):
                raise ValueError('breakdown differs from score')
            out.append(dict(**info,shared=len(affected),repeat_ns=sum(map(sum,affected.values())),
                            own_ns=direct,external_ns=others,score_ns=direct+others))
    best=min(x['score_ns'] for x in out)
    for x in out:x['minimum']=int(x['score_ns']<=best+.001)
    if sum(x['control'] for x in out)!=1:raise ValueError('missing control')
    return out


def collect():
    records=[]
    for j,(history,target) in enumerate(step.histories.items()):
        for seed in step.primary.seeds:
            prior,choices=step.reference(history,seed)
            kept={x['id']:x for x in choices}
            w=ROOT/'runs/primary'/f'v0-s{seed}-{history}'
            def observe(i,s,t,src,candidates,d,k):
                if i not in kept:return
                ref=kept[i]
                available=alternatives(s,t,src,candidates,d,k,target,step.topo.spines)
                selected,=[v for v in available if v['control']]
                cost=min(x['score_ns'] for x in available)
                if not isclose(cost,ref['step_forecast']) or not isclose(selected['score_ns'],ref['base_forecast']):
                    raise ValueError('choice mismatch')
                for item in available:
                    records.append(dict(case=4*j+ref['window'],window=ref['window'],seed=seed,
                           history=history,method=target,id=i,ready_ns=t,src=src,bytes=candidates[0][1],**item))
            replay(w,prior,step.topo,history,decision_hook=observe)
        print(history,len(records),'candidate actions collected',flush=True)
    if len(records)!=960:raise ValueError('wrong coverage')
    return records


def pair_result(rows,base,alt):
    ctrl,=[i for i,r in enumerate(rows) if r['control']]
    selected,=[i for i,r in enumerate(rows) if (r['dst'],r['path'])==(alt['destination'],alt['route'])]
    if not rows[selected]['minimum'] or base['n']!=alt['n'] or base['alive']!=alt['alive']:
        raise ValueError('unexpected chosen action')
    for r,x in [(rows[ctrl],base),(rows[selected],alt)]:
        if ((r['dst'],r['path'])!=(x['destination'],x['route'])
            or not isclose(r['score_ns']/1e3,x['forecast_us'],abs_tol=1e-8)
            or not isclose(x['own_us']+x['old_us'],x['total_us'],abs_tol=1e-8)):
            raise ValueError('measured intervention mismatch')
    outcomes={k:base[k+'_us']-alt[k+'_us'] for k in ('own','old','total','forecast')}
    return dict(base=ctrl,chosen=selected,alive=base['alive'],**outcomes)


def assemble():
    actions=pd.read_csv(alternatives_table)
    data=pd.read_csv(ROOT/'results/step.csv')
    actual=pd.read_csv(ROOT/'results/step_deltas.csv')
    scenes=[]
    if len(actions)!=960 or len(data)!=192 or len(actual)!=96:raise ValueError('coverage')
    for c,s in product(range(8),step.primary.seeds):
        def rows(frame):return frame[(frame['case']==c)&(frame.seed==s)]
        ctrl,treatment=rows(data).sort_values('policy').to_dict('records')
        check,=rows(actual).to_dict('records')
        df=rows(actions)
        options=df.to_dict('records')
        fields=['case','seed','history','method','id','ready_ns','src','bytes','window']
        meta,=df[fields].drop_duplicates().to_dict('records')
        if (meta['history']!=ctrl['history'] or ctrl['n']!=meta['id']+1 or
            len(options)!=(4 if c<4 else 16) or df.duplicated(['dst','path']).any()):
            raise ValueError('unmatched alternatives')
        info=pair_result(options,ctrl,treatment)
        for key in ('own','old','total','forecast'):
            if not isclose(check[key+'_saved_us'],info[key],abs_tol=1e-6):raise ValueError('invalid outcome')
        choices=[{k:v for k,v in x.items() if k not in fields} for x in options]
        scenes.append(dict(**meta,**info,options=choices))
    return scenes


def render(data,path):
    template=(ROOT/'tools/cases.html').read_text()
    if template.count('__CASES__')!=1:raise ValueError('placeholder')
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    path.write_text(template.replace('__CASES__',encoded.replace('<','\\u003c')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--collect',action='store_true',help='Read the original primary timelines, no extra simulation.')
    opt=p.parse_args()
    if opt.collect:write_csv(alternatives_table,collect())
    else:
        dataset=assemble()
        render(dataset,ROOT/'reports/decisions.html')
        print('Matched',len(dataset),'paired decisions')
