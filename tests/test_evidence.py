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
