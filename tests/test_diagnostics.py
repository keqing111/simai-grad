"""Independent tests for distributional and causal checks of the C++ policy."""
import pytest
from src.lab import Fabric,Flow,Offer,simulate


def test_band_boundaries_slowdown_and_losses():
    from src.diagnostics import distribution
    # FCT nanoseconds and 100 Gbit/s links. Smallest flow is 4096 tokens.
    def rows(mult):
        fs=[]
        for i,tok in enumerate([4096,4097,16384,16385]):
            b=tok*1024
            fs.append(dict(id=i,src=0,dst=4,bytes=b,ready_ns=123,
                           finish_ns=123+int(mult[i]*8*b/100)))
        return fs
    a=rows([2,3,3,4])
    b=rows([1,2,3,6])
    info={r['band']:r for r in distribution(a,b,128)}
    assert set(info)=={'all','short','medium','long'}
    assert info['all']['n']==4 and info['medium']['n']==2
    assert info['all']['faster']==2 and info['all']['hurt10']==1
    assert info['long']['p99_slowdown_new']==pytest.approx(6.,abs=1.e-5)
    assert info['short']['mean_base_us']==pytest.approx(671.088)
    assert info['all']['slower']==1 and info['all']['same']==1
    with pytest.raises(ValueError):distribution(a,b[::-1],128)
    b[0]['bytes']+=1
    with pytest.raises(ValueError):distribution(a,b,128)


@pytest.mark.parametrize('policy',['count','rescap','joint+count','joint+rescap',
                                   'joint+social','joint+self','joint+repeat','rack+social','ark_rand','ecmp'])
def test_controller_decisions_and_directional_state(tmp_path,policy):
    from src.diagnostics import replay
    from src.fabric import Spec,demands
    s=Spec(hosts=16,per_leaf=4,n=62,scale=512,load=.83,choices=4,spines=2,
           shape='burst',burst=4)
    demands_in=demands(s,875)
    rows=simulate(tmp_path,s.fabric(),demands_in,policy,seed=875,audit=True)
    result=replay(tmp_path,rows,s.fabric(),policy)
    assert result['n']==62 and result['busy_chosen']>0
    assert result['unavoidable_fixed']>=result['unavoidable_any']
    if policy in ('rescap','count'):assert result['avoidable_fixed']==0
    assert result['checked']==(0 if policy in ('ark_rand','ecmp') else 62)
    rows[2]['up_n']+=1
    with pytest.raises(ValueError,match='state'):replay(tmp_path,rows,s.fabric(),policy)


def test_duplicate_shared_edges_and_corrupt_impact(tmp_path):
    from src.diagnostics import replay
    f=[Flow(0,0,4,1250000),Flow(40000,0,4,1250000)]
    t=Fabric(2,4,1,slow_links=((0,0),))
    a=simulate(tmp_path,t,f,'joint+social',audit=True)
    result=replay(tmp_path,a,t,'joint+social')
    assert result['shared_many']==1
    a[1]['external_ns']+=500
    with pytest.raises(ValueError,match='score'):replay(tmp_path,a,t,'joint+social')


def test_independent_check_rejects_invalid_joint_decision(tmp_path):
    from src.diagnostics import replay
    t=Fabric(4,4,1)
    f=[Flow(0,0,8,1250000),
       Flow(0,4,9,1250000,offers=(Offer(9,1250000),Offer(12,1250000)))]
    a=simulate(tmp_path,t,f,'joint+social',audit=True)
    assert a[1]['dst']==12
    a[1].update(dst=9,down_n=1,estimate_ns=200000,external_ns=100000)
    with pytest.raises(ValueError,match='minimum'):replay(tmp_path,a,t,'joint+social')

@pytest.mark.parametrize('policy',['rack+self','rack+socialcap','joint+socialcap'])
def test_full_score_controls_are_replayed_before_acceptance(tmp_path,policy):
    from src.diagnostics import replay
    topo=Fabric(4,4,2)
    f=[Flow(0,0,8,1250000),
       Flow(40000,0,8,1250000,offers=(Offer(8,1250000),Offer(12,1250000)))]
    a=simulate(tmp_path,topo,f,policy,audit=True)
    result=replay(tmp_path,a,topo,policy)
    assert result['n']==result['checked']==2
    if policy.endswith('socialcap'):
        assert a[1]['external_ns']==100000
    if policy.startswith('rack+'):
        wrong=simulate(tmp_path/'wrong',topo,[f[0],Flow(40000,0,8,1250000)],policy,audit=True)
        with pytest.raises(ValueError,match='preliminary'):replay(tmp_path,wrong,topo,policy)
