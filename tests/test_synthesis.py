import pytest
import pandas as pd


def test_interaction_page_has_paired_holdout_and_keeps_uncertainty(tmp_path):
    from src.document import Book
    from src.synthesis import combination
    from src.interaction import effects
    from src.evaluate import load
    primary=load('primary')
    blocks=[]
    for k in (1,2,4,8):
        for label,val in [('joint_at_rescap',1),('joint_at_social',0 if k==1 else 2.5),
                          ('interaction_rescap_social',-1 if k==1 else 1.5)]:
            blocks.append(dict(choices=k,contrast=label,metric='mean_us',saving_us=val,pairs=8,
                              ci_low=val-2,ci_high=val+2,wins=3))
    df=pd.DataFrame(blocks)
    b=Book(tmp_path)
    combination(b,primary,effects(primary),df)
    doc=b.compose()[0]
    assert all(key in doc for key in ['164.76','340.95','跨过零','1.50','3/8','候选'])
    with pytest.raises(ValueError):combination(Book(tmp_path),primary,effects(primary),df.iloc[1:])


def test_range_does_not_disguise_negative_interaction():
    from src.synthesis import direction
    assert '跨过零' in direction(-1.,3.)
    assert '低于零' in direction(-2.,-1.)
    assert '高于零' in direction(.1,1.)
    with pytest.raises(ValueError):direction(1.,-.5)


def test_same_decisions_are_compared_in_the_summary():
    from src.synthesis import transfer_row
    from src.evaluate import load
    p=load('primary')
    assert transfer_row('main',p)[1:6]==['64','1,536','1/128','12/12','8.40%']
    for bad in [p.assign(choices=1),p.assign(load=.9),p.assign(scale=p.seed)]:
        with pytest.raises(ValueError):transfer_row('mixed',bad)


def test_tallies_equal_registry_cover_every_group_and_include_repeats():
    from src.synthesis import totals
    from src.evidence import expected
    rows=[dict(group=g,trials=n,requests=n*2,network_bytes=n*4096,observed=n)
          for g,n in expected().items()]
    items=totals(pd.DataFrame(rows))
    assert sum(r['trials'] for r in items)==sum(expected().values())
    assert sum(r['bytes'] for r in items)==sum(expected().values())*4096
    with pytest.raises(ValueError):totals(pd.DataFrame(rows[1:]))
    with pytest.raises(ValueError):totals(pd.DataFrame(rows+[rows[1]]))

def test_complete_research_uses_original_payload_and_both_unfavorable_checks(tmp_path):
    from src.synthesis import opening,archive
    from src.document import Book
    from src.evidence import expected
    rows=[dict(group=g,trials=n,requests=n*2,network_bytes=n*4096,observed=n)
          for g,n in expected().items()]
    index=pd.DataFrame(rows)
    b=Book(tmp_path)
    opening(b,index)
    archive(b,index)
    text=b.compose()[0]
    for label in ['研究闭环','4,394','16.37%','2.68%','2.07%','8.40%','逐链路计数','src.closure','tools.reproduce',
                  'QP','PFC','单个种子','原字节','复验','2,048','1,024','首 token']:
        assert label in text,label
    assert not any(k in text for k in ['待完成','计划','开题','TODO','nan%'])


def test_screening_reflects_all_primary_sources(tmp_path):
    from src.review import screening
    from src.document import Book
    b=Book(tmp_path)
    screening(b)
    text=b.compose()[0]
    assert '37 篇' in text and '短流' in text
    assert '建议把贡献' not in text
    assert '主组与缩放组' not in text
    assert '配对缩放组' in text and '关闭逐包出口观察器' in text

def test_ark_comparison_distinguishes_negative_gaps_and_figure_peak(tmp_path):
    from src.document import Book
    from src.synthesis import replication_gap
    from src.timeline import reproduce
    df=pd.DataFrame([dict(seed=20261212,qps=q,policy=p,scale=1,n=1000,bytes=1_681_393_000_000,
                           input_sha=str(q),mean_us=80 if p=='ark' else 100,
                           p95_us=160 if p=='ark' else 200,fallback_count=100)
                     for q in (1,5,10,15,20,25,30) for p in ('ecmp','ark')])
    b=Book(tmp_path)
    replication_gap(b,reproduce(df))
    txt=b.compose()[0]
    for s in ('28.9%','27.3%','−7.30','−14.00','百分点','100.88%','同一批请求'):
        assert s in txt
