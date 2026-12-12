"""Synchronization regression tests without any raw traces or SimAI binary."""
import pytest
from src.pair import inspect,common_prefix,design,references
from src import shards


def synthesis(local):
    from src.lab import Fabric
    fab=Fabric(2,4,4,edge=200,slow_links=((0,0),(1,1)),reduced=25)
    order=shards.choose(fab,99,'best')[0]
    flows=shards.compile_orders(fab,shards.SIZE,order)
    shards.certify(flows,fab,shards.SIZE)
    rows=[]
    # All ranks in rack 0 complete round 0 at t=10 and round 1 at
    # t=11 (t=15 under a global barrier). Rack 1 takes 14 then 1.
    for i,f in enumerate(flows):
        route=f.path if f.src//4!=f.dst//4 else -1
        start=[0,10 if local and f.src<4 else 14,15,16,17,18][f.step]
        elapsed=(10 if f.src<4 else 14) if not f.step else 1
        rows.append(dict(id=i,job=0,step=f.step,src=f.src,dst=f.dst,bytes=f.size,
                         path=route,observed=route,packets=(f.size+8999)//9000,
                         ready_ns=start,launch_ns=start,finish_ns=start+elapsed))
    return fab,flows,rows


def test_exact_clock_and_same_pair_in_two_consecutive_rounds():
    for local in (True,False):
        args=synthesis(local)
        result=inspect(*args,local)
        assert result['early']==(2 if local else 0)
        assert result['early_bytes']==(shards.SIZE if local else 0)
        assert result['span_ns']==result['critical_ns']==19
    _,_,a=synthesis(False)
    _,_,b=synthesis(True)
    assert common_prefix(a,b)==0
    assert common_prefix(a,a)==len(a)
    broken=[dict(a[0],finish_ns=9)]+a[1:]
    with pytest.raises(ValueError,match='history'):common_prefix(broken,b)


def test_fixed_service_replay_distinguishes_wait_from_contention():
    fab,flows,rows=synthesis(False)
    for r in rows:
        if r['step']==1 and r['src']<4:r['finish_ns']+=2
        if r['step']>=2:
            for k in ('ready_ns','launch_ns','finish_ns'):r[k]+=2
    result=inspect(fab,flows,rows,False)
    assert result['critical_ns']==19 and result['span_ns']==21


@pytest.mark.parametrize('error',['early','late','wrong_spine','missing','missing_ack','wrong_release'])
def test_reject_bad_schedules(error):
    fab,flows,rows=synthesis(True)
    if error=='missing':rows.pop()
    if error=='wrong_spine':next(r for r in rows if r['path']>=0)['observed']=-1
    if error=='missing_ack':rows[0]['finish_ns']+=1
    if error=='wrong_release':rows[-1]['launch_ns']+=1
    if error in ('early','late'):
        for r in rows:
            if r['step']==2:
                r['ready_ns']=r['launch_ns']=14 if error=='early' else 16
                r['finish_ns']=r['ready_ns']+1
    with pytest.raises(ValueError):inspect(fab,flows,rows,True)


def test_frozen_matrix_reuses_exact_controls():
    cases=design()
    assert len(set(cases))==len(cases)==283
    assert sum(x[-1]=='global' for x in cases)==3
    assert {x[:4] for x in cases[3:]}==references().keys()
    assert len({(r.topology_sha,r.seed,r.input_sha) for r in references().values()})==221


def test_paired_gains_and_critical_path_accounting():
    import pandas as pd
    from src.pair_audit import compare,tables
    data=pd.DataFrame([
        dict(suite='confirm',count=4,ranks=128,mapping=m,seed=s,global_ns=t,span_ns=u,
             fixed_ns=t-100,early_bytes=300,early=25,bytes=900,topology_sha=str(s),input_sha=m+str(s))
        for m,s,t,u in [('best',5,2000,1500),('auto',4,800,990),('best',4,1000,900),('auto',5,1800,1200)]])
    x=compare(data,'best','auto')
    assert x['n']==2 and x['pair_wins']==x['pair_losses']==1
    assert x['global_mean']==pytest.approx(15.)
    assert x['pair_mean']==pytest.approx(5.)
    assert x['delta_mean']==pytest.approx(-10.)
    with pytest.raises(ValueError):compare(data.iloc[1:],'best','auto')
    stats,clocks=tables(data)
    assert len(stats)==1
    assert (clocks.global_us-clocks.saved_wait_us+clocks.duration_change_us).to_numpy()==pytest.approx(clocks.pair_us.to_numpy())


def test_parallel_logs_show_the_measured_unit(tmp_path,capsys):
    from src.study import parallel
    for record,label in [({'span_ns':1234},'span 1.234 us'),({'span_us':12.3},'span 12.300 us'),
                         ({'mean_us':1.3,'span_us':2},'mean 1.300 us')]:
        parallel([(1,)],lambda _:record,1,tmp_path/'check.csv')
        assert label in capsys.readouterr().out


def test_trace_excerpt_rejects_changed_clock_or_volume():
    from src.pair_example import selected,example,check
    from src.pair import TABLE,OUT
    from src.pair_chapter import timing_chart
    import pandas as pd
    from xml.etree.ElementTree import fromstring
    d=pd.read_csv(TABLE).query("scope=='pair'")
    ref=selected(d)
    clocks=example(d)
    base=pd.read_csv(OUT/'portfolio_examples.csv')
    original=base[(base.mapping=='auto')&(base['count']==32)].sort_values('step')
    assert fromstring(timing_chart(clocks)).tag.endswith('svg')
    for k in ('start_ns','last_start_ns','end_ns','early','early_bytes','qps'):
        bad=clocks.copy()
        bad.loc[2,k]+=1
        with pytest.raises(ValueError):check(bad,ref,original)
