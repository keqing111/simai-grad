import shutil
import subprocess

import pytest

from src import layout_planner as pl


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("native planner needs g++")
    path=tmp_path_factory.mktemp("planner")/"plan"
    subprocess.run(["g++","-O3","-std=c++17","-Wall","-Wextra","-Werror",
                    str(pl.SOURCE),"-o",str(path)],check=True)
    return path


def test_shared_and_shifted_inputs(compiled):
    pairs=pl.inputs()
    assert len(pairs)==104
    chosen=[k for k in pairs if k[0]=="portfolio_confirm" and k[-1]==8302 and k[3] in (16,32)]
    cases=[(pairs[k][0],k[-1]) for k in chosen]
    results=list(pl.native(cases,timed=True,binary=compiled))
    for k,(orders,times) in zip(chosen,results,strict=True):
        fab,records=pairs[k]
        assert len(times)==27 and min(times)>0
        expected=[orders[0]]*fab.per_leaf
        assert (orders!=expected)==(k[3]==32)
        pl.verify_schedule(fab,expected,records['best'])
        pl.verify_schedule(fab,orders,records['auto'])
        with pytest.raises(ValueError):
            pl.verify_schedule(fab,orders,dict(records['auto'],input_sha="0"*64))


def test_native_equality_healthy_and_heterogeneous(compiled):
    trials=list(pl.additional())
    assert len(trials)==1346
    subset=trials[::73]+trials[-3:]+[(pl.net_for(16,w,0,3),3) for w in (4,8)]
    results=list(pl.native(subset,binary=compiled))
    assert len(results)==len(subset)
    for orders,_ in results[-2:]:
        assert all(row==list(range(16)) for row in orders)


@pytest.mark.parametrize("text",["6 4","4 5","4 4 1 1 0 5 1 2 3","4 4 1 1 0 0 2 2 3",
                                  "4 8 3 0 4 0 1 2","2 8 -1 1 1"])
def test_malformed_topology_rejected(compiled,text):
    result=subprocess.run([str(compiled)],input=text,stdout=subprocess.PIPE,text=True)
    assert result.returncode==2 and not result.stdout


def test_decoding_checks_timing_count_and_permutations():
    net=pl.Fabric(2,4,4,edge=200,reduced=25)
    line='2 4 '+'0 1 '*4
    orders,_=pl.decode(line,net,False)
    assert orders==[[0,1]]*4
    for result in [line,line+'2 '*26,line+'2 '*26+'0',line.replace('0','1')+'1 '*27]:
        with pytest.raises(ValueError):pl.decode(result,net,True)


def test_paired_analysis_does_not_count_zero_gain_or_small_net_savings():
    data=pl.inputs()
    case=next(k for k in data if k[0]=='portfolio_confirm' and k[3]==32)
    fab,original=data[case]
    tests={}
    observed=[]
    for seed,saving in enumerate([0,1,20,-5]):
        k=(*case[:-1],seed)
        rows=dict(original,auto=dict(original['auto'],span_us=(1000-saving)*.001),
                  best=dict(original['best'],span_us=1.0))
        tests[k]=(fab,rows)
        row={key:str(value) for key,value in pl.metadata(k,rows).items()}
        for mode,ns in [('shared',10),('full',30),('mask',15)]:
            for block in range(pl.BLOCKS):row[f'{mode}_{block}_ns']=str(ns*pl.REPEAT)
        observed.append(row)
    a=list(pl.summary(tests,observed))[0]
    assert (a['exceeds_planning'],a['communication_faster'],a['mask_faster'])==(1,2,4)
    assert a['extra_us']==.005
    with pytest.raises(ValueError):list(pl.summary(tests,observed[::-1]))
    observed[0]['mask_3_ns']='0'
    with pytest.raises(ValueError):list(pl.summary(tests,observed))



def test_native_shared_plan_all_lanes_match_the_original(tmp_path):
    if not shutil.which('g++'):pytest.skip("native planner needs g++")
    # Include the frozen benchmark in an independent harness. Check all
    # shared rows, including those not used when the shifted option wins.
    program=r"""
#define main benchmark_cli
#include "tools/layout_planner.cpp"
#undef main
int main(){
    Input a{};
    while(std::cin>>a.l>>a.w){
        for(int i=0;i<a.l;++i) std::cin>>a.label[i];
        for(int i=0;i<a.l-1;++i) std::cin>>a.priority[i];
        auto shared_plan=plan(a,SHARED);
        std::cout<<a.l<<' '<<a.w;
        for(int i=0;i<a.w;++i) for(int j=0;j<a.l;++j) std::cout<<' '<<shared_plan[i][j];
        std::cout<<'\n';
    }
}
"""
    path=tmp_path/'shared'
    subprocess.run(['g++',*pl.FLAGS,'-I',str(pl.ROOT),'-x','c++','-','-o',str(path)],
                   input=program,text=True,check=True)
    pairs=pl.inputs()
    cases=[(f,k[-1]) for k,(f,rows) in pairs.items()]
    lines=subprocess.run([str(path)],text=True,input=''.join(pl.request(f,s) for f,s in cases),
                         stdout=subprocess.PIPE,check=True).stdout.splitlines()
    assert len(lines)==104
    for line,(f,s) in zip(lines,cases,strict=True):
        actual,_=pl.decode(line,f,False)
        assert actual==pl.choose(f,s,'best')[0]


def test_domain_checks():
    from dataclasses import replace
    good=pl.net_for(32,8,16,123)
    for params in [dict(leaves=6),dict(leaves=256),dict(per_leaf=16),dict(spines=5),
                   dict(slow_hosts=(0,)),dict(slow_links=((1,0),(1,2))),dict(slow_links=((0,4),)),
                   dict(slow_links=((32,2),)),dict(reduced=100)]:
        with pytest.raises(ValueError):pl.request(replace(good,**params),123)


def test_cost_sensitivity_and_counts():
    from statistics import median
    pairs=pl.inputs()
    all_rows=pl.read_csv(pl.RAW)
    results=pl.check(pairs)
    assert len({k[-1] for k in pairs})==44
    assert len({r['input_sha'] for f,rs in pairs.values() for r in rs.values()})==152
    assert tuple(sum(r[x] for r in results) for x in
                 ('layouts','changed','communication_faster','exceeds_planning'))==(104,48,46,45)
    negative=0
    for r in all_rows:
        savings=int(r['shared_ns'])-int(r['auto_ns'])
        b,_,m=pl.costs(r)
        paired=median(int(r[f'mask_{i}_ns'])-int(r[f'shared_{i}_ns']) for i in range(pl.BLOCKS))/pl.REPEAT
        negative+=m<b
        assert paired>=0
        assert (savings>max(0,paired))==(savings>max(0,m-b))
    assert negative==4



def test_repeat_and_published_claims():
    doc=(pl.ROOT/'docs/layout_planner.md').read_text()
    first,second=pl.published()
    assert len(first)==len(second)==13
    raw_a=pl.read_csv(pl.RAW)
    raw_b=pl.read_csv(pl.OUT/'planner_repeat'/pl.RAW.name)
    for a,b in zip(raw_a,raw_b,strict=True):
        def wins(r):
            baseline,_,mask=pl.costs(r)
            return int(r['shared_ns'])-int(r['auto_ns'])>max(mask-baseline,0)
        assert wins(a)==wins(b)
    names={"portfolio_confirm":"128 端点确认组","shards_control":"128 端点新布局"}
    for r in first:
        if r['ranks']!=r['width']*r['count']:continue
        name=names.get(r['suite'],f"{r['ranks']:,} 端点")
        tab=' | '.join(f"{r[k]:.2f}" for k in ('shared_us','full_us','mask_us','extra_us','sim_saved_us'))
        assert f"| {name} | {r['width']} | {tab} | {r['exceeds_planning']} / {r['layouts']} |" in doc
    assert f"{second[-1]['extra_us']:.2f} 微秒" in doc
