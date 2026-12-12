from copy import deepcopy
import pytest


def subject(joint=True):
    from src.diagnostics import Active
    from src.lab import Fabric
    from src.cases import alternatives
    state=Active(Fabric(4,4,2))
    state.accept(dict(id=0,bytes=1250000,ready_ns=0,finish_ns=100000),state.path(1,8,0))
    return alternatives(state,40000,0,[(8,125000,0),(12,125000,0)],8,0,
                        'joint+social' if joint else 'rescap',2)


def test_all_paths_but_deduplicated_incumbent():
    rows=subject()
    assert len(rows)==4
    a,=filter(lambda z:z['control'],rows)
    assert [a[k+'_n'] for k in ('tx','up','down','rx')]==[0,1,1,1]
    assert a['own_ns']==20000 and a['external_ns']==10000
    assert a['repeat_ns']==30000 and a['shared']==1 and a['score_ns']==30000
    best,=filter(lambda z:z['minimum'],rows)
    assert (best['dst'],best['path'],best['score_ns'])==(12,1,10000)
    fixed=subject(False)
    assert len(fixed)==2 and all(x['dst']==8 and x['external_ns']==0 for x in fixed)
    assert fixed[1]['rx_n']==1 and fixed[1]['own_ns']==10000


def test_reject_predictions_for_unmeasured_actions():
    from src.cases import pair_result
    rows=subject()
    base=dict(destination=8,route=0,forecast_us=30.,n=2,alive=1,own_us=21.,old_us=77.,total_us=98.)
    alt=dict(destination=12,route=1,forecast_us=10.,n=2,alive=1,own_us=11.,old_us=91.,total_us=102.)
    a=pair_result(rows,base,alt)
    assert a['chosen']==3 and a['base']==0 and a['own']==10. and a['old']==-14.
    assert a['total']==-4. and a['forecast']==20.
    for d in [dict(route=0),dict(forecast_us=9.),dict(alive=0),dict(total_us=0)]:
        with pytest.raises(ValueError):pair_result(rows,base,{**alt,**d})
    bad=deepcopy(rows)
    bad[1]['control']=1
    with pytest.raises(ValueError):pair_result(bad,base,alt)


def test_interactive_view_has_no_remote_dependencies(tmp_path):
    from src.cases import render
    path=tmp_path/'local.html'
    render([{'x':'</script>'}],path)
    data=path.read_text()
    assert '__CASES__' not in data and '<script src=' not in data
    assert 'https://' not in data and 'http://' not in data
    assert 'id="matrix"' in data and 'id="history"' in data and 'id="old"' in data
    assert '"x":"</script>"' not in data
