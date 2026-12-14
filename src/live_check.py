"""Rebuild every decoder candidate set from local SimAI finish callbacks."""
import csv
import pandas as pd
from .live import ROOT,OUT,ALT,METHODS,EXTRA,inputs,sidecar,reconstruct
from .lab import render
from .study import sha,digest,metrics,verify_fct
from .recheck import require


def check():
    d = pd.concat([pd.read_csv(p) for p in [OUT,ALT]])
    verified = 0
    for (scene,shape,seed),g in d.groupby(['scene','shape','seed']):
        spec,_,offset,parent,owners,blocks = inputs(scene,shape,seed-14001)
        require(set(g.method)==set(METHODS).union(EXTRA if scene!='large' else ()), 'incomplete methods')
        for row in g.to_dict('records'):
            m = row['method']
            w = ROOT/'runs/live'/f'{scene}-{shape}-{seed}-{m}'
            require(row['offset']==offset and row['parent_sha']==sha(w/'traffic.txt')==
                    digest(render(spec.fabric(),parent)) and row['keys_sha']==sha(w/'cache.txt')==
                    digest(sidecar(spec.cache_blocks,m,owners,blocks)), 'unexpected live input')
            with (w/'flows.csv').open() as f:
                ends = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
            flows,counts = reconstruct(spec.cache_blocks,m,parent,owners,blocks,ends)
            require(all(row[k]==v for k,v in counts.items()),'incorrect LRU counts')
            ref = w/'reference'
            require(sha(ref/'traffic.txt')==row['input_sha']==digest(render(spec.fabric(),flows)),
                    'reconstructed candidates diverged')
            for name in ('flows.csv','fct.txt','pfc.txt','topo.txt','SimAI.conf'):
                require(sha(w/name)==sha(ref/name),'stock comparison mismatch')
            require(row['flow_sha']==sha(w/'flows.csv') and row['qp_sha']==sha(w/'fct.txt'),
                    'changed receipts')
            verify_fct(w,ends)
            summary = metrics(ends)
            for k in ('mean_us','p95_us','p99_us','n','bytes'):
                require(abs(summary[k]-row[k])<1e-8, 'bad live summary')
            verified += 1
    require(verified==288,'expected 288 online runs')
    print(verified,'live trials, each matched to a separate replay')


if __name__=='__main__':
    check()
