"""Exchange auditor tests. No simulator or generated result files required."""
import pytest


def test_complete_independent_suites():
    from src.exchange_audit import suites
    d=suites(True)
    assert {k:len(v) for k,v in d.items()}==dict(dev=120,test=18,validate=224,stress=96,scale=96,large=80)
    assert len(set().union(*d.values()))==634


def test_input_and_quota_checks():
    from src.exchange_audit import Case, matrix, verify_policy
    from src.exchange import Scenario,demands,route
    for h,s,l,m,seed in ((64,'flat',25,32,5511),(64,'moe',100,32,5513),
                         (128,'hot',50,128,5574),(256,'moe',25,128,5602)):
        expected=matrix(h,s,seed)
        scenario=Scenario(h,s,64,l)
        assert expected==demands(scenario,seed)
        for policy in ('min','quota','quota-lane','avoid','min-lane','avoid-lane','equal',
                       'paired','paired-split','greedy','rail'):
            case=Case(h,s,l,m,seed,policy)
            mapping={}
            for q in route(scenario,expected,policy):
                mapping.setdefault((q.src,q.dst),{})[q.path]=q.size
            verify_policy(case,expected,mapping)
            edge=next(iter(mapping.values()))
            edge[next(iter(edge))]+=1
            with pytest.raises(ValueError):
                verify_policy(case,expected,mapping)


def test_timeline_groups_fragments_before_quantiles():
    from src.exchange_audit import Case, timeline
    x=Case(64,'moe',25,32,5511,'equal')
    inp=((0,8,8192),(1,9,8192))
    rows=[dict(id=i,src=i//4,dst=i//4+8,bytes=2048,observed=i%4,path=i%4,
               ready_ns=0,launch_ns=0,finish_ns=10000+i*1000,packets=1) for i in range(8)]
    out=timeline(x,inp,rows)
    assert out['cct_us']==17 and out['mean_us']==15
    assert out['p95_message_us']==pytest.approx(16.8)
    for bad in ([dict(rows[0],observed=1),*rows[1:]],rows[1:],
                [*rows[:-1],dict(rows[-1],launch_ns=2)], [*rows[:-1],dict(rows[-1],packets=0)]):
        with pytest.raises(ValueError):timeline(x,inp,bad)


def test_misrouting_even_if_message_totals_correct():
    from src.exchange_audit import Case, verify_policy
    with pytest.raises(ValueError):
        verify_policy(Case(128,'moe',25,128,5571,'quota'),
                      ((0,8,1300),),{(0,8):{0:130,1:130,2:520,3:520}})
    with pytest.raises(ValueError):
        verify_policy(Case(128,'moe',25,128,5571,'count'),
                      ((0,8,8192),),{(0,8):{0:8192}})


def test_seedwise_paired_statistics():
    from src.exchange_audit import contrast
    def row(t):
        return dict(cct_us=t,mean_us=t*.8,p95_message_us=t*.95,qp_count=6)
    a={s:row(t) for s,t in [(2,1),(4,10)]}
    b={s:row(t) for s,t in [(4,5),(2,2)]}
    r=contrast(a,b)
    assert r['gain_pct']==pytest.approx(-25.) and r['wins']==1 and r['losses']==1
    assert r['lo95_pct']==pytest.approx(-100.) and r['hi95_pct']==pytest.approx(50.)
    with pytest.raises(ValueError):contrast(a,{2:b[2]})


def test_aliases_and_integrity():
    from src.exchange_audit import Case,receipt_key,validate_receipts
    left=Case(64,'moe',100,32,5511,'equal')
    right=Case(64,'moe',100,32,5511,'quota')
    row=dict(logical_sha='a'*64,input_sha='b'*64,qp_sha='c'*64,
             executable='d'*64,qp_count='50',bytes='400',pfc_pause='0',drops='0')
    tables={left:dict(row,policy=left.policy),right:dict(row,policy=right.policy)}
    logs=[dict(**receipt_key(c,r),normalized_sha='e'*64,packets=100,
               flows_sha='f'*64,pfc_sha='0'*64,config_sha='1'*64) for c,r in tables.items()]
    assert len(validate_receipts(tables,logs))==1
    with pytest.raises(ValueError):validate_receipts(tables,logs[:1])
    with pytest.raises(ValueError):validate_receipts(tables,[logs[0],dict(logs[1],flows_sha='2'*64)])
    tables[left]['cct_us']='123'
    with pytest.raises(ValueError):validate_receipts(tables,logs)
