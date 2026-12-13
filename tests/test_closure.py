import pandas as pd
import pytest


def test_empty_partial_and_independently_checked_counts(tmp_path):
    from src.closure import progress
    from src.study import sha
    (tmp_path/'audit').mkdir()
    assert progress('paper',2,tmp_path)==(0,0)
    path=tmp_path/'paper.csv'
    df=pd.DataFrame([{'n':1,'bytes':2},{'n':2,'bytes':3}])
    df.iloc[:1].to_csv(path,index=False)
    assert progress('paper',2,tmp_path)==(1,0)
    rec=dict(group='paper',trials=2,requests=3,observed=0,network_bytes=5,
             executable_sha='a'*64,table_sha=sha(path))
    audit=tmp_path/'audit'/'paper.csv'
    pd.DataFrame([rec]).to_csv(audit,index=False)
    with pytest.raises(ValueError):progress('paper',2,tmp_path)
    df.to_csv(path,index=False)
    with pytest.raises(ValueError,match='hash'):progress('paper',2,tmp_path)
    pd.DataFrame([dict(rec,table_sha=sha(path))]).to_csv(audit,index=False)
    assert progress('paper',2,tmp_path)==(2,2)
    with pytest.raises(ValueError):progress('paper',1,tmp_path)


def test_pilots_share_one_audit_and_shift_name(tmp_path):
    from src.closure import progress
    from src.study import sha
    (tmp_path/'audit').mkdir()
    p=tmp_path/'shift.csv'
    p.write_text('us\n1\n')
    rec=dict(group='solo',trials=1,requests=48,network_bytes=14680064,
             observed=0,executable_sha='a'*64,table_sha=sha(p))
    pd.DataFrame([rec,dict(rec,group='pilot_incast')]).to_csv(tmp_path/'audit/pilots.csv',index=False)
    assert progress('solo',1,tmp_path)==(1,1)


def test_miniature_requires_real_matches_and_every_policy(tmp_path,monkeypatch):
    from src import closure
    policies=closure.POLICIES
    refs=[dict(trial=f'primary/v0-s3101-{k}',n=2,bytes=8192,input_sha='x',qp_sha=k,pfc_sha='y') for k in policies]
    monkeypatch.setattr(closure.receipts,'read',lambda tag:refs)
    monkeypatch.setattr(closure.receipts,'ROOT_RUN',tmp_path)
    results=pd.DataFrame([dict(case=0,policy=k,seed=3101,n=2,bytes=8192,
                         input_sha='t',mean_us=v,p95_us=v*2,p99_us=v*3)
                         for k,v in zip(policies,[20,18,16,12,10])])
    monkeypatch.setattr(closure,'load',lambda tag:results)
    def fake(work,spec,seed,policy,**kwargs):
        work.mkdir(exist_ok=True)
        (work/'policy').write_text(policy)
        return results[results.policy==policy].iloc[0].to_dict()
    monkeypatch.setattr(closure,'run_one',fake)
    monkeypatch.setattr(closure,'check_run',lambda work,row,paths:dict(observed=2))
    monkeypatch.setattr(closure.receipts,'receipt',lambda work:dict(n=2,bytes=8192,input_sha='x',
                        qp_sha=(work/'policy').read_text(),pfc_sha='y'))
    effects=closure.sample(3101)
    assert [r['gain_pct'] for r in effects]==pytest.approx([20,100/9,100/6])
    refs[-1]['qp_sha']='damaged'
    with pytest.raises(ValueError,match='qp_sha'):closure.sample(3101)
    assert list(tmp_path.iterdir())==[]
    with pytest.raises(ValueError):closure.sample(999)


@pytest.mark.parametrize('group',['neighbors','release16'])
def test_raw_closure_rejects_changed_repeated_flow_tables(tmp_path,monkeypatch,group):
    from src import closure,evidence,release,neighbors,fidelity,fair
    # Exercise the actual byte comparisons without relying on a complete published study.
    index=pd.DataFrame([dict(group='primary',trials=1,requests=1,network_bytes=64,observed=1)])
    index.to_csv(tmp_path/'index.csv',index=False)
    monkeypatch.setattr(evidence,'BASE',tmp_path)
    monkeypatch.setattr(evidence,'check_manifest',lambda:1)
    monkeypatch.setattr(evidence,'registry',lambda:index)
    monkeypatch.setattr(evidence,'expected',lambda:{})
    monkeypatch.setattr(evidence,'duplicate_comparison',lambda raw:None)
    monkeypatch.setattr(fidelity,'verify_published',lambda:None)
    monkeypatch.setattr(fair,'validate',lambda:None)
    if group=='neighbors':
        module=neighbors
        seeds=range(3101,3113)
        policies=['joint+social','rescap']
        reference='primary'
        monkeypatch.setattr(release,'verify',lambda raw=False:None)
    else:
        module=release
        seeds=(20261212,*range(3901,3906))
        policies=['ark','ecmp']
        reference='match16'
    frame=pd.DataFrame([dict(case=0,seed=s,policy=p,n=10) for s in seeds for p in policies])
    monkeypatch.setattr(module,'load',lambda tag:frame)
    monkeypatch.setattr(module,'ROOT',tmp_path)
    for tag in (group,reference):
        work=tmp_path/'runs'/tag/f'v0-s{seeds[0]}-{policies[0]}'
        work.mkdir(parents=True)
        for name in ('traffic.txt','fct.txt','pfc.txt'):(work/name).write_text('same')
        (work/'flows.csv').write_text(tag)
    with pytest.raises(ValueError,match='differ|changed repeated control'):closure.check(raw=True)


def test_raw_index_checks_group_identity_for_main_probe_and_mixed(tmp_path,monkeypatch):
    from src import closure,evidence,evaluate,extras
    monkeypatch.setattr(evidence,'BASE',tmp_path)
    monkeypatch.setattr(evaluate,'groups',{'primary':None})
    monkeypatch.setattr(evaluate,'audit_group',lambda tag:dict(group=tag,trials=2))
    index=pd.DataFrame([dict(group=k,trials=2) for k in ('primary','probe','mixed')])
    for tag in ('probe','mixed'):
        (tmp_path/f'{tag}.csv').write_text('trial\n1\n2\n')
        monkeypatch.setattr(extras,'verify_'+tag,lambda d,path:dict(group=path.name,trials=len(d)))
    closure.verify_raw_groups(index)
    monkeypatch.setattr(extras,'verify_probe',lambda d,path:dict(group='other',trials=len(d)))
    with pytest.raises(ValueError,match='probe raw audit mismatch for group'):
        closure.verify_raw_groups(index)
