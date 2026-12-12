"""Static tests for MCCL role permutations. No simulator or network access."""
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from src.rail_xml import describe, remap


HERE = Path(__file__).resolve().parents[1]
PLANS = HERE / 'build/mccl/astra-sim-alibabacloud/inputs/msccl/mccl/failure_2/priority-9'


def fixture(ag=False):
    """Direct exchanges, except A2A routes one chunk from 0 to 9 via GPU 8."""
    root = ET.Element('algo', name='unit', proto='Simple', nchannels='2', ngpus='16',
                      inplace='1', outofplace='0', minBytes='1', maxBytes='0',
                      coll='allgather' if ag else 'alltoall', nchunksperloop='64' if ag else '16')
    for u in range(16):
        ET.SubElement(root, 'gpu', id=str(u), i_chunks='0' if ag else '16',
                      o_chunks='64' if ag else '16', s_chunks='1' if not ag and u == 8 else '0')

    def block(rank, send=-1, recv=-1, chan=0):
        return ET.SubElement(root[rank], 'tb', id=str(len(root[rank])), send=str(send),
                             recv=str(recv), chan=str(chan))

    def step(tb, kind, a, b, dep=-1, needed=False):
        ET.SubElement(tb, 'step', s=str(len(tb)), type=kind, srcbuf=a[0], srcoff=str(a[1]),
                      dstbuf=b[0], dstoff=str(b[1]), cnt='1', depid=str(dep),
                      deps='0' if dep >= 0 else '-1', hasdep='1' if needed else '0')

    for u in range(16):
        for v in range(16):
            if u == v:
                if not ag:
                    step(block(u), 'cpy', ('i', u), ('o', u))
                continue
            if not ag and (u, v) == (0, 9):
                continue
            send, recv = block(u, send=v), block(v, recv=u)
            for j in range(4 if ag else 1):
                a, b = (('o', 4*u+j),)*2 if ag else (('i', v), ('o', u))
                step(send, 's', a, b)
                step(recv, 'r', a, b)
    if not ag:
        step(block(0, send=8, chan=1), 's', ('i', 9), ('s', 0))
        dep = block(8, recv=0, chan=1)
        step(dep, 'r', ('i', 9), ('s', 0), needed=True)
        step(block(8, send=9, chan=1), 's', ('s', 0), ('o', 0), dep=int(dep.get('id')))
        step(block(9, recv=8, chan=1), 'r', ('s', 0), ('o', 0))
    return root


def xml(root):
    ET.indent(root)
    return ET.tostring(root).replace(b' />', b'/>') + b'\n'


def test_a2a_rank_offsets_scratch_local_dependencies_and_pxn_load():
    original = fixture()
    data = xml(original)
    assert remap(data, 0) == data
    assert describe(data) == (9, 7, *([8]*14))
    moved = remap(data, 1)
    assert describe(moved) == (7, 9, *([8]*14))
    assert remap(moved, 1) == data
    new = ET.fromstring(moved)
    assert [int(g.get('id')) for g in new] == list(range(16))
    first, relay = new[1][-1], new[9][-1]
    assert first.get('send') == '9' and first[0].get('srcoff') == '8'
    assert first[0].get('dstoff') == '0' and relay[0].get('srcoff') == '0'
    assert relay.get('send') == '8' and relay[0].get('dstoff') == '1'
    assert new[9].get('s_chunks') == '1' and new[8].get('s_chunks') == '0'
    for old, rank in [(0, 1), (8, 9), (9, 8)]:
        for a, b in zip(original[old], new[rank], strict=True):
            assert all(a.get(k) == b.get(k) for k in ('id', 'chan'))
            for s, t in zip(a, b, strict=True):
                assert all(s.get(k) == t.get(k) for k in ('s', 'depid', 'deps', 'hasdep'))
    for rank, gpu in enumerate(new):
        own, = (s for s in gpu.iter('step') if s.get('type') == 'cpy')
        assert own.get('srcoff') == own.get('dstoff') == str(rank)


def test_ag_maps_entire_four_chunk_groups_without_reordering_chunks():
    data = xml(fixture(ag=True))
    moved = remap(data, 7)
    new = ET.fromstring(moved)
    for rank, gpu in enumerate(new):
        for tb in gpu:
            u = rank if tb.get('send') != '-1' else int(tb.get('recv'))
            assert [(int(s.get('srcoff')), int(s.get('dstoff'))) for s in tb] == [
                (4*u+j, 4*u+j) for j in range(4)]
    assert describe(moved) == (32,)*16
    assert remap(moved, 7) == data


@pytest.mark.parametrize('rail', [-1, 8, 0.5, True, None])
def test_invalid_rail(rail):
    with pytest.raises(ValueError, match='rail'):
        remap(b'', rail)


@pytest.mark.parametrize('which', ['peer', 'order', 'count', 'offset', 'depid', 'flag',
                                   'capacity', 'missing', 'rank', 'channel', 'contributor'])
def test_reject_bad_input_before_mapping(which):
    root = fixture()
    if which == 'peer':
        root[0][-1].set('send', '16')
    elif which == 'order':
        root[0][-1][0].set('s', '2')
    elif which == 'count':
        root[0][-1][0].set('cnt', '2')
    elif which == 'offset':
        root[8][-2][0].set('srcoff', '1')
    elif which == 'depid':
        root[8][-1][0].set('depid', '0')
    elif which == 'flag':
        root[8][-2][0].set('hasdep', '0')
    elif which == 'capacity':
        root[8].set('s_chunks', '0')
    elif which == 'missing':
        del root[9][-1]
    elif which == 'rank':
        root[1].set('id', '0')
    elif which == 'channel':
        root[9][-1].set('chan', '0')
    elif which == 'contributor':
        # Both ends agree on an in-bounds but semantically incorrect input.
        root[0][-1][0].set('srcoff', '8')
        root[8][-2][0].set('srcoff', '8')
    data = xml(root)
    for check in (describe, lambda b: remap(b, 2)):
        with pytest.raises(ValueError, match='contributor' if which == 'contributor' else None):
            check(data)


def test_unmatched_final_slot_and_cyclic_scratch_forwarding():
    root = fixture()
    del root[15][-1]  # remove GPU 15's local copy, leaving all network pairs intact
    with pytest.raises(ValueError, match='missing output'):
        describe(xml(root))
    root = fixture()
    for u, v in [(2, 3), (3, 2)]:
        gpu = root[u]
        gpu.set('s_chunks', '1')
        start = len(gpu)
        for j, kind in enumerate(('r', 's')):
            tb = ET.SubElement(gpu, 'tb', id=str(start+j), chan='1',
                               send=str(v) if j else '-1', recv='-1' if j else str(v))
            ET.SubElement(tb, 'step', type=kind, s='0', cnt='1', srcbuf='s', dstbuf='s',
                          srcoff='0', dstoff='0', depid=str(start) if j else '-1',
                          deps='0' if j else '-1', hasdep='0' if j else '1')
    with pytest.raises(ValueError, match='cyclic'):
        describe(xml(root))


@pytest.mark.parametrize('file,sha,normal', [
    ('1x2x8_MCCL_AG_Fail2.xml', '7b9ee658ea48cef302acbf940e3f67076e1e376ef0e43e217a0004dade0a1f85', 8),
    ('MCCL_1x2x8_Fail2.xml', '5522594633b27c2b799a556083b1e35544b8f41873415e07ee8a9b29a86bc3c8', 9)])
def test_author_plans_when_present(file, sha, normal):
    path = PLANS / file
    if not path.is_file():
        pytest.skip('external MCCL artifact unavailable')
    data = path.read_bytes()
    assert sha256(data).hexdigest() == sha
    for k in range(8):
        mapped = remap(data, k)
        assert describe(mapped) == tuple(1 if i%8 == k else normal for i in range(16))
        assert remap(mapped, k) == data
