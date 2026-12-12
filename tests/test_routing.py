"""Causal decisions using directed links in SimAI with different sources and receivers."""
from dataclasses import replace
from pathlib import Path
import csv
import pytest
from src.lab import Flow, Fabric, simulate

def test_directed_resources_cross_pairs_and_reuse(tmp_path):
    # leaf 0->2, 0->3, 1->2, 1->3. ARK per pair reuses path 0 four times.
    f=[Flow(i,s,d,1048576) for i,(s,d) in enumerate([(0,8),(1,12),(4,9),(5,13)])]
    topo=Fabric(leaves=4,per_leaf=4,spines=2)
    a=simulate(tmp_path/'a',topo,f,'ark',audit=True)
    b=simulate(tmp_path/'b',topo,f,'count',audit=True)
    assert [r['path'] for r in a]==[0]*4
    x=[r['path'] for r in b]
    assert x[0]==x[3]!=x[2]==x[1]
    assert max(r['finish_ns'] for r in b)<100000
    assert min(r['finish_ns'] for r in a)>150000
    assert [(r['up_n'],r['down_n']) for r in b]==[(0,0)]*4
    assert (a[-1]['up_n'],a[-1]['down_n'])==(1,1)


@pytest.mark.parametrize('policy',['p2c','count','cap','work','ff','ark_rand','src','dst'])
def test_assignment_respects_actual_route_and_releases_transfers(tmp_path,policy):
    f=[Flow(i,i,4+i,18000) for i in range(4)]+[Flow(100000,0,4,1024)]
    rows=simulate(tmp_path,Fabric(2,4,2),f,policy,audit=True)
    assert all(r['path']==r['observed'] for r in rows)
    assert rows[0]['path']!=rows[1]['path']
    assert rows[-1]['up_n']==rows[-1]['down_n']==rows[-1]['rx_n']==0
    if policy in ('ff','ark_rand'):
        assert [r['fallback'] for r in rows]==[0,0,1,1,0]


def test_saturation_and_large_active_flow(tmp_path):
    # Same number active on each path. Capped demand of the small flow is smaller.
    flows=[Flow(0,0,4,2**21),Flow(1,1,5,4096),Flow(2,2,6,131072)]
    rows=simulate(tmp_path,Fabric(2,4,2),flows,'cap',audit=True)
    assert rows[0]['path']!=rows[1]['path']==rows[2]['path']
    assert rows[2]['up_n']==rows[2]['down_n']==1


def test_capacity_is_directional_and_is_not_ignored(tmp_path):
    f=[Flow(0,0,4,200000),Flow(1,4,0,200000)]
    fab=Fabric(2,4,2,slow_links=((1,0),))
    rows=simulate(tmp_path,fab,f,'count',audit=True)
    assert [(r['path'],r['up_n'],r['down_n']) for r in rows]==[(1,0,0)]*2


def test_choice_sets_and_heterogeneous_penalties(tmp_path):
    from src.lab import Offer
    a=Flow(0,0,4,524288)
    b=Flow(1,1,4,524288,offers=(Offer(4,524288),Offer(5,524288)))
    fixed=simulate(tmp_path/'base',Fabric(2,4,2),[a,b],'count',audit=True)
    assert fixed[1]['dst']==4 and fixed[1]['rx_n']==1
    for name in ['jsq+ecmp','jsq+count','joint+count','joint+cap']:
        c=simulate(tmp_path/name,Fabric(2,4,2),[a,b],name,audit=True)
        assert c[1]['dst']==5 and c[1]['rx_n']==0
    busy=replace(b,offers=(Offer(4,524288),Offer(5,524288,250000)))
    out=simulate(tmp_path/'busy',Fabric(2,4,2),[a,busy],'joint+cap',audit=True)
    assert out[1]['dst']==4 and out[1]['penalty_ns']==0
    hot=replace(b,offers=(Offer(4,524288),Offer(5,32768,500)))
    out=simulate(tmp_path/'hot',Fabric(2,4,2),[a,hot],'netkv+ark',audit=True)
    assert out[1]['dst']==5 and out[1]['bytes']==32768 and out[1]['penalty_ns']==500


def test_admission_sees_both_receiving_uplink_and_destination(tmp_path):
    from src.lab import Offer
    # Two free hosts, only the second rack has an idle ingress.
    f=[Flow(0,0,8,1048576),Flow(1,4,9,65536,offers=(Offer(9,65536),Offer(12,65536)))]
    topo=Fabric(4,4,1)
    r=simulate(tmp_path/'jsq',topo,f,'jsq+count',audit=True)
    q=simulate(tmp_path/'joint',topo,f,'joint+count',audit=True)
    assert r[1]['dst']==9 and q[1]['dst']==12
    assert q[1]['finish_ns']<r[1]['finish_ns']


def test_invalid_offers_cannot_change_source_or_default(tmp_path):
    from src.lab import Offer
    for offers in [(Offer(4,1),),(Offer(4,2),Offer(4,3)),(Offer(4,2),Offer(0,2)),
                   (Offer(4,2),Offer(5,2,-1)),(Offer(4,2),Offer(15,2))]:
        with pytest.raises(ValueError):
            simulate(tmp_path,Fabric(2,4,2),[Flow(0,0,4,2,offers=offers)],'joint+count')


def test_control_delay_and_release_staleness(tmp_path):
    f=[Flow(0,0,4,9000),Flow(0,1,5,9000),Flow(30000,2,6,9000)]
    a=simulate(tmp_path/'ideal',Fabric(2,4,2),f,'count',audit=True)
    b=simulate(tmp_path/'lag',Fabric(2,4,2),f,'count',extra=[5000,50000,1000],audit=True)
    assert [r['launch_ns']-r['ready_ns'] for r in b]==[6000,7000,6000]
    assert a[2]['up_n']==0 and b[2]['up_n']==1
    assert b[1]['path']!=b[0]['path']
    assert len((tmp_path/'lag'/'schedule_ns.txt').read_text().splitlines())==3


def test_reject_binary_change(tmp_path):
    from src.study import execute
    t=Fabric(2,4,2)
    f=[Flow(0,0,4,18000)]
    execute(tmp_path,t,f,'ecmp',33)
    fake=tmp_path/'changed'
    fake.write_text('new')
    with pytest.raises(ValueError,match='cache'):
        execute(tmp_path,t,f,'ecmp',33,binary=fake)


def test_remaining_estimate_and_marginal_delay_once_per_other_flow(tmp_path):
    # Same path and endpoints. 40 us at 100 Gb/s = 500,000 B of virtual service.
    f=[Flow(0,0,4,1250000),Flow(40000,0,4,1250000)]
    a=simulate(tmp_path/'a',Fabric(2,4,1),f,'social',audit=True)
    assert [(r['estimate_ns'],r['external_ns']) for r in a]==[(100000,0),(160000,60000)]
    b=simulate(tmp_path/'b',Fabric(2,4,1),f,'socialcap',audit=True)
    assert b[1]['estimate_ns']==200000 and b[1]['external_ns']==100000


def test_virtual_clock_accounts_for_shared_tx_without_revealing_future(tmp_path):
    # First two QPs share one transmitter, so each progresses 250 kB in 40 us.
    f=[Flow(0,0,4,1250000),Flow(0,0,5,1250000),Flow(40000,1,4,1250000)]
    a=simulate(tmp_path/'a',Fabric(2,4,2),f,'social',audit=True)
    assert a[0]['path']!=a[1]['path']
    assert a[2]['estimate_ns']==180000 and a[2]['external_ns']==80000
    b=simulate(tmp_path/'b',Fabric(2,4,2),f+[Flow(50000,3,6,33333)],'social',audit=True)
    for i in range(3):
        for field in ('path','port','dst','estimate_ns','external_ns'):
            assert a[i][field]==b[i][field]


def test_rack_aggregate_and_bottleneck_on_distinct_candidates(tmp_path):
    from src.lab import Offer
    t=Fabric(4,4,2)
    f=[Flow(0,0,8,1048576),Flow(1,1,9,1048576),
       Flow(2,4,10,32768,offers=(Offer(10,32768),Offer(12,32768)))]
    for alg in ['rack+cap','rack+count','joint+rescap','joint+social','joint+reswork','joint+socialcap']:
        r=simulate(tmp_path/alg,t,f,alg,audit=True)
        assert r[-1]['dst']==12 and r[-1]['down_n']==0


@pytest.mark.parametrize('policy,expected',[('joint+self',0),('joint+repeat',240000),('joint+social',60000)])
def test_cost_term_ablation_isolates_overlap(tmp_path,policy,expected):
    f=[Flow(0,0,4,1250000),Flow(40000,0,4,1250000)]
    a=simulate(tmp_path,Fabric(2,4,1),f,policy,audit=True)
    assert (a[-1]['estimate_ns'],a[-1]['external_ns'])==(160000,expected)


def test_actual_choices_with_equal_host_penalties_do_not_change_ark(tmp_path):
    from src.lab import Offer
    f=[Flow(i*3000,i%4,8+i%4,32768,offers=(Offer(8+i%4,32768),Offer(12+i%4,32768))) for i in range(36)]
    t=Fabric(4,4,2)
    a=simulate(tmp_path/'tier',t,f,'netkv+ark',audit=True)
    b=simulate(tmp_path/'first',t,f,'ark',audit=True)
    assert a==b


def test_social_cost_deduplicates_at_the_slowest_shared_link(tmp_path):
    # Both flows traverse the same 50 Gbps trunk and same 100 Gbps NICs.
    # Bottleneck has delivered 250 kB of 1.25 MB. External term = 160 us.
    f=[Flow(0,0,4,1250000),Flow(40000,0,4,1250000)]
    t=Fabric(2,4,1,slow_links=((0,0),))
    a=simulate(tmp_path,t,f,'joint+social',audit=True)
    assert a[1]['estimate_ns']==360000
    assert a[1]['external_ns']==160000
