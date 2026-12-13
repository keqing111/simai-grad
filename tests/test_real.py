from dataclasses import replace
from src.fabric import Spec
import pytest


def test_previous_only_and_capacity():
    from src.real import warm_cache
    # Complete blocks only. A cache hit cannot use a future request.
    records=[(0,600,[1,2]),(100,1300,[1,3,8]),(300,1100,[4,5,6])]
    h=warm_cache(records,2,1,3,seed=8)
    assert h==[{1,3}]
    assert warm_cache(records,3,1,2,seed=8)==[{4,5}]
    with pytest.raises(ValueError): warm_cache(records,4,1,2,seed=2)


def test_reverse_lru_and_independent_prefix_accounting():
    from src.real import replay, CacheSpec
    from src.trace_audit import recent_blocks, prefix_counts
    history=[(0,1200,[1,2,3]),(1,1024,[1,4]),(2,900,[5,6])]
    assert recent_blocks(history,[0,0,1],2)=={0:{1,4},1:{5}}
    rows=[(0,1200,[0,1,2])]*128+[(1000,1024,[0,1]),(1500,1034,[8,1,2])]
    s=CacheSpec(hosts=16,offset=128,n=2,load=0,scale=128,choices=4,cache_blocks=4)
    flows,_=replay(s,5,rows)
    counts=prefix_counts(s,5,rows,flows)
    assert counts['no_hit']==counts['shared_hit']==1 and counts['different']==0
    options=flows[0].offers
    flows[0]=replace(flows[0],offers=(replace(options[0],size=1),*options[1:]))
    with pytest.raises(ValueError, match='candidate payload'):
        prefix_counts(s,5,rows,flows)


def test_cache_source_counts_are_per_sender_and_keep_same_tick_completions():
    from src.evaluate import check_cache_sources
    def flow(src,t,end,n):
        return dict(src=src,ready_ns=t,launch_ns=t,finish_ns=end,tx_n=n)
    rows=[flow(0,0,5,0),flow(1,1,6,0),flow(0,5,12,1),flow(0,6,14,1)]
    check_cache_sources(rows)
    with pytest.raises(ValueError,match='source count'):
        check_cache_sources([*rows,flow(0,7,15,1)])
    with pytest.raises(ValueError,match='ordered'):
        check_cache_sources([*rows,flow(1,5,10,1)])


def test_integer_netkv_replay_checks_capping_and_metadata():
    from src.evaluate import check_netkv
    entry=dict(policy='netkv+social',choices=2,edge=100,netkv_active_max=30,cap_hits=1,cap_changes=1)
    traffic=['0 0 5 200 -1 -1 0 0 5 200 0 6 100 180']
    flows=[dict(tx_n=30,dst=5)]
    check_netkv(entry,flows,traffic)
    with pytest.raises(ValueError,match='cap_changes'):
        check_netkv({**entry,'cap_changes':0},flows,traffic)
    with pytest.raises(ValueError,match='destination'):
        check_netkv(entry,[dict(tx_n=30,dst=6)],traffic)


def test_cache_preserves_last_token_and_offer_identity():
    from src.real import replay, CacheSpec
    rows=[(0,1200,[0,1,2]) for _ in range(128)]
    rows.extend([(1000,1024,[0,1]),(1500,1034,[0,1,2])])
    s=CacheSpec(hosts=16,offset=128,n=2,load=0,scale=1,choices=4,cache_blocks=4)
    a,meta=replay(s,5,rows)
    assert all(o.size==512*131072 for o in a[0].offers)
    assert all(o.size==10*131072 for o in a[1].offers)
    assert meta['uncached_bytes']==(1024+1034)*131072
    assert meta['min_bytes']==522*131072 and meta['differing']==0
    b,_=replay(replace(s,penalty=True),5,rows)
    assert any(o.penalty_ns!=0 for q in b for o in q.offers)
    assert [(x.src,x.dst,x.size,x.start_ns) for x in a]==[(x.src,x.dst,x.size,x.start_ns) for x in b]


def test_netkv_cpp_corresponds_to_formula_and_raw_records(tmp_path):
    from src.real import task,CacheSpec
    from src.evaluate import check_run
    rows=[(i*2,900+500*(i%3),[i%5,7,8,9]) for i in range(160)]
    spec=CacheSpec(hosts=16,offset=64,n=96,scale=16,choices=4,load=.6,penalty=True,cache_blocks=3)
    # This fixture stays below the 16-flow cap. See checks/netkv_tests.py for saturation.
    from src.lab import BIN
    a=task(tmp_path/'a',spec,22,'netkv+ark',rows=rows,binary=BIN)
    b=task(tmp_path/'b',spec,22,'joint+social',rows=rows,binary=BIN)
    assert a['netkv_active_max']<=16 and a['cap_hits']==a['cap_changes']==0
    assert a['input_sha']==b['input_sha'] and a['differing']>0
    assert a['min_bytes']<=a['bytes']<=a['uncached_bytes']
    assert a['mean_total_us']>a['mean_us']
    assert check_run(tmp_path/'a',a,True)['requests']==96
    with pytest.raises(ValueError,match='mean_total_us'):
        check_run(tmp_path/'a',dict(a,mean_total_us=a['mean_us']),True)


def test_public_slice_bounds_and_natural_load():
    from src.real import traces
    for name,g in traces.items():
        for s in g.specs:
            if s.shape=='conversation':assert 0<=s.offset<s.offset+s.n<=12031
            if s.shape=='toolagent':assert 0<=s.offset<s.offset+s.n<=23608
            if s.shape=='synthetic':assert 0<=s.offset<s.offset+s.n<=3993
    assert {'natural','timestamp','mixedcache'}<=set(traces)
    assert all(s.scale==1 and s.load==0 for s in traces['natural'].specs)


def test_full_trace_digest_is_checked_if_locally_cached():
    from src.fabric import TRACE_DIGEST,trace_data,ROOT
    if not all((ROOT/'runs/traces'/f'{k}.jsonl').exists() for k in TRACE_DIGEST):
        pytest.skip('optional pinned public input absent')
    assert [len(trace_data(k)) for k in TRACE_DIGEST]==[12031,23608,3993]

def test_counter_checks_include_netkv_eligibility_under_overload():
    from src.real import counter_effect
    from src.lab import Offer
    opts=(Offer(4,3200,1300),Offer(5,1600,4900))
    assert counter_effect(opts,40,4,100)==(1,1)
    assert counter_effect(opts,16,4,100)==(0,0)
    assert counter_effect(opts,17,4,100)==(1,0)
    with pytest.raises(ValueError,match='choice'):counter_effect(opts,40,5,100)
