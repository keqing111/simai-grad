import pytest


def test_minimal_replication_requires_exactly_the_pilots():
    from tools.reproduce import stages,tags
    steps=list(stages('pilots',4))
    assert {cmd[1] for cmd in steps}=={'tools/native_smoke.sh','src.pilots','src.study','src.baseline','src.receipts'}
    assert tags('pilots')=={'solo','pilot_ark','pilot_collectives','pilot_stagger','pilot_topology','pilot_incast'}
    assert not any('paper' in c for c in steps)
    with pytest.raises(ValueError):list(stages('pilots',0))


def test_full_pipeline_has_every_group_and_all_prerequisites():
    from tools.reproduce import stages,tags
    from src.evidence import expected
    from src.evaluate import groups
    steps=list(stages('full',16))
    modules=[s[1] for s in steps]
    assert set(expected())==tags('full')
    evaluated=[t for s in steps if s[1]=='src.evaluate' for t in s[2:] if not t.startswith('--')]
    assert sorted(evaluated)==sorted(groups)
    assert modules.index('src.neighbors')>modules.index('src.design')
    last_trace=max(i for i,c in enumerate(steps) if c[1]=='src.real')
    assert last_trace<modules.index('src.trace_audit')<modules.index('src.cache_ties')<modules.index('src.evidence')
    assert modules.index('src.fidelity')>max(i for i,c in enumerate(steps) if c[1]=='src.evaluate')
    assert modules.index('src.cases')<modules.index('src.evidence')
    assert modules.index('src.closure')>modules.index('src.evidence')
    assert modules[-3:]==['src.closure','src.explorer','src.report']
    assert steps[-1]==['-m','src.report']  # Default replay only needs the Markdown dependencies.
    for s in steps:
        if s[1]=='src.design' and 'scale2k' in s:assert int(s[s.index('--workers')+1])<=2


def test_isolation_no_output_overwrite_and_resume(tmp_path):
    from tools.reproduce import isolated
    for name in ('tools','src','bin','results'):(tmp_path/name).mkdir()
    for name in ('src/marker.py','tools/task.py','bin/SimAIReplay','results/primary.csv'):
        (tmp_path/name).write_text(name)
    target=isolated('pilots',tmp_path)
    assert (target/'src/marker.py').read_text()=='src/marker.py'
    assert (target/'bin/SimAIReplay').read_text()=='bin/SimAIReplay'
    assert not (target/'results/primary.csv').exists()
    (target/'results/primary.csv').write_text('replica')
    assert isolated('pilots',tmp_path)==target
    assert (target/'results/primary.csv').read_text()=='replica'
    assert (tmp_path/'results/primary.csv').read_text()=='results/primary.csv'
    (tmp_path/'src/marker.py').write_text('changed')
    with pytest.raises(ValueError,match='changed'):isolated('pilots',tmp_path)
    with pytest.raises(ValueError):isolated('../../',tmp_path)


def test_cross_check_rejects_mismatching_qp_log(tmp_path):
    from tools.reproduce import compare
    a,b=tmp_path/'refs',tmp_path/'new'
    for f in (a,b):
        f.mkdir()
        (f/'x.csv').write_text('trial,n,bytes,input_sha,qp_sha,pfc_sha\nx,1,2,3,4,5\n')
    assert compare(a,b,{'x'})==1
    (b/'x.csv').write_text('trial,n,bytes,input_sha,qp_sha,pfc_sha\nx,1,2,3,0,5\n')
    with pytest.raises(ValueError,match='qp_sha'):compare(a,b,{'x'})

@pytest.mark.parametrize('profile',['pilots','full'])
def test_native_baseline_is_generated_in_the_isolated_directory(profile,tmp_path):
    from tools.reproduce import stages,invocation
    steps=list(stages(profile,2))
    i=next(j for j,cmd in enumerate(steps) if cmd[1]=='src.baseline' and 'pilots' in cmd)
    native=[j for j,args in enumerate(steps) if invocation(args)==['bash','tools/native_smoke.sh']]
    assert len(native)==1 and native[0]<i
    assert invocation(steps[i])[1:]==steps[i]

def test_factored_inference_follows_receipts_and_precedes_audit():
    from tools.reproduce import stages
    commands=list(stages('full',2))
    names=[s[1] for s in commands]
    assert names.index('src.receipts')<names.index('src.factors')<names.index('src.evidence')
    assert 'factorial' in commands[names.index('src.diagnostics')]


@pytest.mark.parametrize('name',['pilots','full'])
def test_nested_lab_uses_outer_directory_budget(tmp_path,name):
    from src.design import project_folder,project_usage
    from tools.reproduce import isolated
    lab=tmp_path/'simai_lab'
    for sub in ('src','tools','bin'):(lab/sub).mkdir(parents=True)
    base=isolated(name,lab)
    (tmp_path/'sibling.bin').write_bytes(b'x'*100000)
    assert project_folder(base)==project_folder(lab)==tmp_path
    assert project_usage(base)==project_usage(lab)>=100000
    assert project_folder(tmp_path/'other'/'runs'/'replica'/name)==tmp_path/'other'/'runs'/'replica'
