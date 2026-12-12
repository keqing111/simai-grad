import pandas as pd
import pytest


def test_crossover_complete_and_unique():
    from src.mccl_tables import service_pairs
    plans=['nccl','mccl_noreopt','mccl_reopt']
    m=pd.DataFrame([dict(workload=op+'-2147483648_bytes',failure_type='failure_2',
                         algorithm=alg,observed_ns=200) for op in ['ag','a2a'] for alg in plans])
    rows=pd.DataFrame([dict(collective=op,placement=rail,plan=alg,variant=policy,
                     service='FIFO' if (alg=='nccl')==(policy=='paper') else 'LIFO',observed_ns=100)
          for op in ['ag','a2a'] for alg in plans for rail in ['rail0','rail1']
          for policy in ['paper','cross'] if (rail,policy)!=('rail0','paper')])
    d=service_pairs(m,rows)
    assert len(d)==12 and d.fifo_ns.sum()+d.lifo_ns.sum()==3000
    assert set(d.location_ratio)=={1.,.5}
    with pytest.raises(ValueError):service_pairs(m,rows.iloc[1:])
    with pytest.raises(ValueError):service_pairs(m,pd.concat([rows,rows.iloc[:1]]))
    rows.loc[0,'service']='FIFO'
    with pytest.raises(ValueError):service_pairs(m,rows)


def test_batch_formula():
    from src.mccl_tables import batches
    items=pd.DataFrame([dict(workload='DeepSeek671B-'+phase,failure_type=mode,
                             algorithm='nccl',observed_ns=(200 if phase=='grad' else 100)*(j+1))
                    for phase in ('grad','transformer') for j,mode in enumerate(
                    ('no_failure','failure_1','failure_2','failure_3'))])
    r=batches(items)
    assert r.batch_ns.tolist()==[38600*i for i in range(1,5)]
    assert r.slowdown.tolist()==[1.,2.,3.,4.]
    items.loc[0,'algorithm']='mccl_reopt'
    with pytest.raises(ValueError):batches(items)
