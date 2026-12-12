import pytest
from src.rails import replace_link,design,analyze
from src.mccl import shifted
import pandas as pd


def test_one_degraded_link():
    data=''.join(f'{i} {18+i} {50 if not i else 400}Gbps 0.0005ms 0\r\n' for i in range(8)).encode()
    assert replace_link(data,1)==shifted(data)
    for k in range(1,8):
        r=replace_link(data,k)
        assert r.count(b' 50Gbps ')==1 and r.count(b'\r\n')==8
        assert f'{k} {18+k} 50Gbps '.encode() in r
    for k in [0,8,-1]:
        with pytest.raises(ValueError):replace_link(data,k)
    with pytest.raises(ValueError):replace_link(data+data,4)
    assert len(design())==len(set(design()))==40


def test_reattach_controls():
    rows=[dict(collective=o,rail=k,plan=p,service=s,observed_ns=200 if p!='remap' else 20,
               topo_sha=str(k),workload_sha=o,binary_sha='a',system_sha=(s+'h' if p=='healthy' else s))
          for o,k,p,s in design()]
    df=pd.DataFrame(rows)
    tr=pd.DataFrame([dict(collective=o,placement='rail1',variant=v,plan=p,service=s,observed_ns=200,
                   topo_sha='1',workload_sha=o,binary_sha='a',system_sha=s+('h' if p=='mccl_noreopt' else ''))
                   for o in ['ag','a2a'] for v,s in [('paper','LIFO'),('cross','FIFO')]
                   for p in ['mccl_noreopt','mccl_reopt']])
    old=pd.DataFrame([dict(workload=o+'-2147483648_bytes',failure_type='failure_2',algorithm='mccl_reopt',
                      observed_ns=20,binary_sha='a') for o in ['ag','a2a']])
    out=analyze(df,tr,old)
    assert len(out)==16 and set(out.ratio_to_native_location)=={1}
    assert set(out.gain_over_stale_pct)=={90}
    for bad in (df.iloc[:-1],pd.concat([df,df.iloc[:1]])):
        with pytest.raises(ValueError):analyze(bad,tr,old)
    df.loc[0,'topo_sha']='wrong'
    with pytest.raises(ValueError):analyze(df,tr,old)
