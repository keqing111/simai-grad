import pytest
from collections import Counter


def test_native_8_endpoint_per_host_checks_are_stronger_than_volume_only(tmp_path):
    from src.baseline import native_bytes
    f=tmp_path/'fct'
    target=146800640
    # Synthetic 8-host ring with one QP per host to check arithmetic.
    lines=[f'{0x0b000001+(i<<8):08x} {0x0b000001+(((i+1)%8)<<8):08x} 1 100 {target} 0 1 1\n' for i in range(8)]
    f.write_text(''.join(lines))
    assert native_bytes(f)==(8,1174405120)
    f.write_text(lines[0]+''.join(lines[:-1]))
    with pytest.raises(ValueError):native_bytes(f)


def test_timed_input_bytes_for_ark_pair(tmp_path):
    from src.study import ark_traffic,execute
    from src.lab import Fabric
    from src.baseline import verify_pair
    f=ark_traffic(777,25,12,256)
    results=[]
    for policy in ('ecmp','ark'):
        r=execute(tmp_path/policy,Fabric(),f,policy,777,audit=True)
        results.append(dict(seed=777,policy=policy,qps=25,scale=256,**r))
    verify_pair(results)
    with pytest.raises(ValueError):verify_pair(results[:1])
    with pytest.raises(ValueError):verify_pair([results[0],{**results[1],'seed':123}])


def test_spine_overlap_counts_half_open_at_release():
    from src.baseline import occupancy
    rows=[dict(ready_ns=s,finish_ns=e,path=p) for p,s,e in
          [(0,0,200),(0,200,400),(0,175,300),(1,10,210),(1,400,600)]]
    m=occupancy(rows,2)
    assert m['peak_single']==2
    assert m['peak_total']==3
    assert m['underused_fraction']==pytest.approx(90/600)
