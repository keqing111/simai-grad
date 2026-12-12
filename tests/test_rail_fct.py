"""Small, offline tests for the MCCL Fail2 audit. No simulator or build tree required."""
from collections import Counter
from io import BytesIO

import pytest

from src import rail_fct as rf


def design():
    tables = {s:[] for s in ['mccl', 'transfer', 'rails']}
    for c in rf.cases():
        row = dict(collective=c.op, observed_ns='5000', service=c.service, binary_sha='a'*64)
        if c.suite == 'mccl':
            row.update(stage='E3-mccl', workload=c.workload, schedule='mccl/failure_2/priority-9/'+rf.FILES[c.op],
                       failure_type='failure_2', algorithm='mccl_reopt')
        elif c.suite == 'transfer':
            row.update(placement='rail1', plan='mccl_reopt', variant='paper' if c.service=='LIFO' else 'cross')
        else:
            row.update(rail=str(c.rail), plan=c.plan)
        tables[c.suite].append(row)
    return tuple(tables.values())


def test_exact_cohort_ignores_other_algorithms_and_off_scope_controls():
    native, old, more = design()
    native += [dict(native[0], algorithm='mccl_noreopt'), dict(native[1], failure_type='failure_1')]
    old += [dict(old[0], placement='rail0'), dict(old[1], plan='nccl')]
    more.append(dict(more[0], plan='healthy'))
    result = rf.index_tables(native, old, more)
    assert len(result) == 34
    assert Counter(c.suite for c in result) == dict(mccl=2, transfer=4, rails=28)
    assert Counter(c.service for c in result) == dict(FIFO=4, LIFO=30)
    with pytest.raises(ValueError):
        rf.index_tables(native, old[1:], more)
    with pytest.raises(ValueError):
        rf.index_tables(native, old, more+[more[0]])
    with pytest.raises(ValueError):
        rf.index_tables(native, old, [dict(more[0], binary_sha='b'*64)]+more[1:])
    with pytest.raises(ValueError):
        rf.index_tables(native, old[1:], more+[dict(more[0], rail=1, plan='stale')])


def test_exact_names_and_native_command():
    c = rf.Case('ag', 0, 'reference', 'LIFO')
    name = 'native120001_e3_ag-2147483648_bytes_failure_2_mccl_reopt'
    assert c.trace_name('bin -t 1 -r '+name) == name+'.fct.txt'
    for other in [name+'x', name.replace('_ag-', '_a2a-'), name.replace('failure_2','failure_3'),
                  name.replace('_reopt', '_noreopt'), name.replace('e3_', 'e2_'), '../'+name]:
        with pytest.raises(ValueError):
            c.trace_name('bin -r '+other)
    with pytest.raises(ValueError):
        c.trace_name('bin -r wrong -r '+name)
    assert rf.Case('ag',1,'stale','FIFO').trace_name() == 'location_ag_rail1_cross_mccl_reopt.fct.txt'
    assert rf.Case('ag',1,'stale','LIFO').trace_name() == 'location_ag_rail1_paper_mccl_reopt.fct.txt'
    assert rf.Case('a2a',1,'remap','FIFO').trace_name() == 'renamed_a2a_rail1_remap_FIFO.fct.txt'
    assert rf.Case('a2a',7,'stale','LIFO').trace_name() == 'renamed_a2a_rail7_stale_LIFO.fct.txt'


def test_transfer_expands_pxn_and_pipeline(monkeypatch):
    # An off-rail send from 0 to 9 must first traverse local 0 -> 1.
    monkeypatch.setattr(rf, 'describe', lambda data: (0, 1) + (0,)*14)
    plan = b'<algo nchunksperloop="64"><gpu id="0"><tb send="9" chan="3">' \
           b'<step type="s" cnt="1"/></tb></gpu></algo>'
    counts, blocks = rf.plan_counts(plan)
    assert counts == {(0,1,3):64, (1,9,3):64}
    assert blocks[1] == 1
    assert rf.volumes(counts)[2][1] == 32*rf.MIB


# Two reused channels on GPU pair 1 -> 9. Global order is deliberately not chronological.
FCT = (b'0b000101 0b000901 10001 100 524288 3011 92000 87996\n'
       b'0b000101 0b000901 10000 100 524288 3012 89000 87996\n'
       b'0b000101 0b000901 10001 100 524288 3011 180000 87996\n'
       b'0b000101 0b000201 10000 100 524288 3013 2600 1614\n')
EXPECTED = Counter({(1,9,2):2, (1,9,1):1, (1,2,0):1})


def test_qp_creation_and_message_completions_have_different_units():
    r = rf.scan(BytesIO(FCT), EXPECTED, 1, 183011, 95000)
    assert (r['messages'], r['qps'], r['last_ack_ns'], r['first_qp_ns']) == (4, 3, 183011, 3011)
    assert r['slow_tx_bytes'] == r['cross_bytes'] == 3*rf.PIECE
    assert r['total_bytes'] == 4*rf.PIECE and r['slow_rx_bytes'] == 0
    assert r['slow_last_ack_ns'] == r['last_ack_ns'] and r['after_rank0'] == 2
    assert rf.standalone(0,8,1) == 12907 and rf.standalone(9,1,1) == 87996
    with pytest.raises(ValueError):
        rf.standalone(1,8,1)
    with pytest.raises(ValueError, match='stop'):
        rf.scan(BytesIO(FCT), EXPECTED, 1, 95000, 95000)
    with pytest.raises(ValueError, match='profiles'):
        rf.scan(BytesIO(FCT), Counter({(1,9,3):3, (1,2,0):1}), 1, 183011, 95000)


@pytest.mark.parametrize('old,new', [(b'0b000101',b'0b001101'), (b'87996', b'12907'),
                                     (b'524288', b'524287'), (b' 100 ', b' 101 '),
                                     (b'3011 180000', b'3012 179999'),
                                     (b'10001', b'10002'), (b'180000', b'91000')])
def test_corrupt_trace(old, new):
    with pytest.raises(ValueError):
        rf.scan(BytesIO(FCT.replace(old,new)), EXPECTED, 1, 183011, 95000)


def test_rank_zero_and_backend_clocks_plus_gpu_totals():
    case = rf.Case('ag',1,'stale','FIFO')
    tx, rx, _ = rf.volumes(EXPECTED)
    log = f"""Found matching MSCCL XML algorithm for Group#0 (TP): {case.xml}
Var is: scheduling-policy: ,val is: FIFO
all passes finished at time: 95000, id of first layer: allgather, id: 0
All messages finished. Stopping simulation at time 183011.
"""
    log += ''.join(f'All data sent from node {u} is {tx[u]}\nAll data received by node {u} is {rx[u]}\n'
                   for u in range(16))
    assert rf.check_log(log,case,183011,tx,rx) == 95000
    for wrong in [log.replace('FIFO','LIFO'), log.replace('95000','200000'),
                  log.replace('Fail2.xml','Fail3.xml'), log.replace('sent from node 2','sent from node 3')]:
        with pytest.raises(ValueError):
            rf.check_log(wrong, case, 183011, tx, rx)


def test_public_summary_when_available():
    if not rf.TABLE.is_file():
        pytest.skip('table not published')
    source = rf.index_tables(*(rf.read(rf.OUT/(s+'.csv')) for s in ('mccl','transfer','rails')))
    records = rf.read(rf.TABLE)
    rf.verify(records, source)
    assert rf.markdown(records) == rf.DOC.read_text()
    for field in ['slow_tx_bytes','qps','last_ack_ns','messages','run_log_sha','fct_name']:
        wrong = [dict(records[0], **{field:'0'})] + records[1:]
        with pytest.raises(ValueError):
            rf.verify(wrong, source)
