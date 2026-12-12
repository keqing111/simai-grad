import pytest
import pandas as pd


def test_numerical_text_does_not_hide_regressions():
    from src.review import percent,grid,improvement
    assert improvement(100,121)==pytest.approx(-21.)
    assert percent(-1.57)=='−1.6%'
    assert percent(10)=='10.0%'
    assert percent(0.)=='0.0%'
    with pytest.raises(ValueError):improvement(0.,2.)
    with pytest.raises(ValueError):percent(float('nan'))
    with pytest.raises(ValueError):grid(['a','b'],[['bad']])
    assert grid(['a','b'],[[2,3]]).splitlines()==['| a | b |','|---|---|','| 2 | 3 |']


def test_pilot_chapter_preserves_scope_and_measured_values(tmp_path):
    from src.document import Book
    from src.review import screening,design_pages
    b=Book(tmp_path)
    screening(b)
    design_pages(b)
    md,html=b.compose()
    for key in ['59.691','17.92%','7.75','125','NetKV','BWR','ARK','CASSINI','P95','SimAI','128 KiB']:
        assert key in md, key
    assert 'figures/paths.svg' in md and (tmp_path/'figures/paths.svg').exists()
    assert len(b.pages)>=5
    assert '<table>' in html and '<img' in html
    assert 'NaN' not in md and 'TODO' not in md


def test_paper_figure_is_built_only_from_full_pairs(tmp_path):
    from src.review import paper_rows
    rows=[]
    for q in (1,5,10,15,20,25,30):
        for p in ('ecmp','ark'):
            rows.append(dict(seed=10,qps=q,policy=p,n=1000,input_sha=str(q),scale=1,bytes=1000000,
                             mean_us=100000 if p=='ecmp' else 90000,p95_us=111000,
                             fallback_count=18 if p=='ark' else 0))
    df=pd.DataFrame(rows)
    out=paper_rows(df)
    assert out.shape[0]==7 and out.loc[25,'mean']==pytest.approx(10)
    assert out.loc[25,'fallback']==pytest.approx(1.8)
    for bad in [df.iloc[:-1],pd.concat([df,df.iloc[:1]]),df.assign(scale=256)]:
        with pytest.raises(ValueError):paper_rows(bad)


def test_proposal_has_topic_motivation_and_no_confirmatory_claims(tmp_path):
    from src.review import proposal
    b=proposal(tmp_path)
    assert len(b.pages)==7 and b.pages[0][-1]=='cover'
    b.save('proposal')
    md=(tmp_path/'proposal.md').read_text()
    assert '研究问题' in md and '判定标准' in md
    assert '选题依据' in md and '均值' in md
    assert '95% 置信区间为' not in md
