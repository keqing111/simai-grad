import pytest


def example(root):
    from src.study import write_csv,sha
    table=root/'mixed.csv'
    write_csv(table,[dict(n=2,training_flows=3,bytes=100,training_bytes=200)])
    rec=dict(group='mixed',trials=1,requests=5,network_bytes=300,observed=4,executable_sha='a'*64,table_sha=sha(table))
    return rec,table


def test_table_identity_including_training_and_missing_observations(tmp_path):
    from src.evidence import verify
    rec,table=example(tmp_path)
    assert verify(rec,tmp_path)==rec
    for bad in [dict(requests=2),dict(network_bytes=100),dict(observed=6),dict(trials=2),dict(executable_sha='abc')]:
        with pytest.raises(ValueError):verify({**rec,**bad},tmp_path)
    table.write_text('bad data')
    with pytest.raises(ValueError,match='hash'):verify(rec,tmp_path)


def test_manifest_rejects_damaged_or_missing_published_files(tmp_path):
    from src.evidence import build_manifest,check_manifest
    (tmp_path/'audit').mkdir()
    example(tmp_path)
    extra=tmp_path/'audit/group.csv'
    extra.write_text('ok')
    build_manifest(tmp_path)
    assert check_manifest(tmp_path)==2
    s=(tmp_path/'SHA256SUMS').read_text()
    assert str(tmp_path) not in s and 'audit/group.csv' in s
    extra.write_text('bad')
    with pytest.raises(ValueError):check_manifest(tmp_path)
    extra.unlink()
    with pytest.raises(ValueError):check_manifest(tmp_path)
    extra.write_text('ok')
    (tmp_path/'untracked.csv').write_text('extra')
    with pytest.raises(ValueError):check_manifest(tmp_path)


def test_every_experiment_has_a_distinct_audit_entry():
    from src.evidence import expected
    from src.evaluate import groups
    assert set(groups)<=set(expected())
    assert set(['mixed','probe','paper','pilot_ark','solo'])<=set(expected())
    assert expected()['primary']==336
    assert expected()['neighbors']==144
    assert expected()['mixed']==192
    assert expected()['step']==192
    assert sum(expected()[k] for k in expected() if k.startswith('pilot') or k=='solo')==133


def control(trial,seed):
    return dict(trial=trial,n=10,bytes=800,input_sha='a'*64,qp_sha=f'{seed:064x}',pfc_sha='c'*64)


@pytest.mark.parametrize('tag,field',[('neighbors','input_sha'),('release16','qp_sha'),('mixed','pfc_sha')])
def test_repeated_receipts_match_by_seed_and_policy(tmp_path,monkeypatch,tag,field):
    from src import evidence,receipts
    from src.study import write_csv
    monkeypatch.setattr(receipts,'PUBLISHED',tmp_path)
    for group in ('primary','neighbors','match16','release16'):
        for_primary=group in ('primary','neighbors')
        seeds=range(3101,3113) if for_primary else (20261212,*range(3901,3906))
        policies=['rescap','joint+social'] if for_primary else ['ecmp','ark']
        rows=[control(f'{group}/v0-s{s}-{p}',s) for s in seeds for p in policies]
        write_csv(tmp_path/f'{group}.csv',rows)
    rows=[control(f'mixed/v{case}-s{s}-ecmp',s) for s in range(5201,5207) for case in (1,2,3,4)]
    write_csv(tmp_path/'mixed.csv',rows)
    assert evidence.repeated_receipts()==48
    damaged=receipts.read(tag)
    damaged[-1][field]='f'*64
    write_csv(tmp_path/f'{tag}.csv',damaged[::-1])
    with pytest.raises(ValueError,match=field):evidence.repeated_receipts()


@pytest.mark.parametrize('field',['qp_sha','pfc_sha','n','bytes'])
def test_paper_repeats_allow_extra_candidates_but_require_identical_packet_logs(tmp_path,monkeypatch,field):
    import pandas as pd
    from src import evidence,receipts
    from src.study import write_csv
    monkeypatch.setattr(receipts,'PUBLISHED',tmp_path/'receipts')
    monkeypatch.setattr(evidence,'BASE',tmp_path)
    policies=['ecmp','ark']
    data=[dict(policy=p,seed=20261212,qps=25,n=10,bytes=800,mean_us=7,median_us=6,
               p95_us=9,p99_us=10,max_us=12,span_us=32,fallback_count=0,pfc_pause=0)
          for p in policies]
    write_csv(tmp_path/'paper.csv',data)
    monkeypatch.setattr(evidence,'load',{'unscaled16':pd.DataFrame(data)}.__getitem__)
    paper=[control(f'paper/s20261212-r25-{p}',20261212) for p in policies]
    large=[dict(control(f'unscaled16/v0-s20261212-{p}',20261212),input_sha='d'*64) for p in policies]
    write_csv(receipts.PUBLISHED/'paper.csv',paper)
    write_csv(receipts.PUBLISHED/'unscaled16.csv',large)
    evidence.duplicate_comparison()
    large[1][field]='f'*64 if field.endswith('_sha') else 999
    write_csv(receipts.PUBLISHED/'unscaled16.csv',large)
    with pytest.raises(ValueError,match=field):evidence.duplicate_comparison()
