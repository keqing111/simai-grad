"""End-to-end checks. Each run executes the actual SimAI packet simulator."""
from pathlib import Path
import subprocess
import os
import csv
import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT/'bin/SimAIReplay'


def run(tmp_path, flows, policy='ecmp', leaves=2, hosts=4, spines=2, **options):
    assert BIN.exists(), 'SimAI does not yet accept timed flows in bin/SimAIReplay'
    from src.lab import Fabric, Flow, simulate
    work = tmp_path/policy
    work.mkdir(exist_ok=True)
    fabric = Fabric(leaves=leaves, per_leaf=hosts, spines=spines)
    simulate(work, fabric, [f if isinstance(f, Flow) else Flow(*f) for f in flows], policy, audit=True, **options)
    with (work/'flows.csv').open() as inp:
        rows = [dict((k, int(v)) for k, v in row.items()) for row in csv.DictReader(inp)]
    assert len(rows)==len(flows)
    return sorted(rows, key=lambda r:r['id'])


def test_single_sender_wire_time_and_timestamp(tmp_path):
    # 1,250,000 B at 100 Gb/s needs >=100,000 ns, plus hops, headers, ACK and startup.
    r, = run(tmp_path, [(12345, 0, 4, 1_250_000)])
    assert r['ready_ns']==12345 and r['bytes']==1_250_000
    assert 100_000 < r['finish_ns']-r['ready_ns'] < 125_000
    assert r['observed'] == r['path'] and r['packets']==139


def test_reserve_four_distinct_spines_then_reuse_released_slot(tmp_path):
    flows = [(0,i,i+4,1_250_000) for i in range(4)]+[(300000,0,4,100000)]
    rows=run(tmp_path,flows,'ark',spines=4)
    assert [r['path'] for r in rows]==[0,1,2,3,0]
    assert all(r['path']==r['observed'] and r['packets']>0 for r in rows)
    assert all(r['finish_ns']-r['ready_ns']<125_000 for r in rows)
    assert len(set(r['port'] for r in [rows[0],rows[-1]]))==2


def test_fallback_cannot_release_another_flows_reservation(tmp_path):
    # First two are long. A short fallback completes before flow 4 arrives.
    rows=run(tmp_path,[(0,0,4,3_000_000),(1,1,5,3_000_000),
                       (2,2,6,10000),(40000,3,7,10000)],'ark')
    assert rows[2]['finish_ns']<40000
    assert [r['fallback'] for r in rows]==[0,0,1,1]


def test_forced_collision_per_pair_and_spatial_reuse(tmp_path):
    rows=run(tmp_path,[(0,0,4,1_250_000,0),(0,1,5,1_250_000,0),
                       (0,8,12,1_250_000,0)],'fixed',leaves=4)
    assert all(r['path']==r['observed']==0 for r in rows)
    assert rows[2]['finish_ns']<125_000
    assert max(r['finish_ns'] for r in rows[:2])>=200000


def test_host_link_bottleneck_not_eliminated_by_steering(tmp_path):
    rows=run(tmp_path,[(0,0,4,1_250_000),(0,1,4,1_250_000)],'ark')
    assert {r['observed'] for r in rows}=={0,1}
    assert max(r['finish_ns'] for r in rows)>=200000


def test_delay_barrier_and_local_traffic(tmp_path):
    rows=run(tmp_path,[(0,0,1,8192,-1,3,0),(50,1,4,200000,-1,3,0),
                       (0,4,1,1024,-1,3,1,2200)],'ark')
    assert rows[0]['path']==-1 and rows[0]['finish_ns']<rows[1]['finish_ns']
    assert rows[2]['ready_ns']==rows[1]['finish_ns']+2200


def test_no_self_or_empty_flow(tmp_path):
    assert BIN.exists()
    for case in [[(0,0,0,20)],[(0,1,3,0)],[(0,10,2,10)]]:
        with pytest.raises(ValueError):
            run(tmp_path, case)


def test_seed_pairing(tmp_path):
    flows = [(i*1000,i%4,4+i%4,50000) for i in range(19)]
    a=run(tmp_path,flows,'ecmp',seed=911)
    b=run(tmp_path,flows,'ecmp',seed=911)
    assert a==b
    c=run(tmp_path,flows,'ecmp',seed=912)
    assert [r['path'] for r in a]!=[r['path'] for r in c]

@pytest.mark.parametrize('size,mtu,packets',[(9000,9000,1),(18000,9000,2),
                                             (9001,9000,2),(17992,9000,2),
                                             (12288,4096,3),(20480,10000,3)])
def test_ack_frees_one_send_even_for_full_or_tiny_last_packet(tmp_path,size,mtu,packets):
    rows=run(tmp_path,[(0,1,4,size),(12000,1,4,size)],'ark',mtu=mtu)
    assert [(r['bytes'],r['packets']) for r in rows]==[(size,packets)]*2


def test_hpcc_keeps_priority_and_sequence_intact_through_three_switches(tmp_path):
    rows=run(tmp_path,[(0,0,4,2**20),(0,1,4,2**20)],'ark',cc=3)
    assert len(rows)==2
    assert all(r['packets']>=117 and r['path']==r['observed'] for r in rows)
    assert max(r['finish_ns'] for r in rows)>=167772


def test_reject_switch_fanout_above_build_bound():
    from src.lab import Fabric
    with pytest.raises(ValueError): Fabric(leaves=129,per_leaf=2).topology()
    with pytest.raises(ValueError): Fabric(leaves=2,per_leaf=121,spines=8).topology()


def test_repeated_simultaneous_barriers_are_deterministic(tmp_path):
    from src.pilots import allreduce
    flows=[]
    for i in (0,1):
        flows += allreduce([x+i*4 for x in [0,1,2,3,8,9,10,11]],2**20,'rab',
                          job=i,iters=4,compute=150000,paths=4)
    args=dict(hosts=8,spines=4,seed=71)
    rows = run(tmp_path,flows,'fixed',**args)
    for _ in range(2):
        assert run(tmp_path,flows,'fixed',**args)==rows
