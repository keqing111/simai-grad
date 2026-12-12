import pytest
import pandas as pd
from tools.check_allreduce import cases_for, compare_sample, compare_rows
from src.layout_supplement import check_receipt,check_timing
from src.portfolios import OUT


def test_only_one_layout_no_duplicate_execution():
    d=pd.read_csv(OUT/'portfolio_confirm.csv')
    subset=cases_for(d,8302)
    assert len(subset)==8 and set(subset['count'])=={16,32}
    assert subset.input_sha.nunique()<len(subset)
    with pytest.raises(ValueError):cases_for(d,42)
    with pytest.raises(ValueError):cases_for(subset.iloc[1:],8302)


def test_checks_actual_fcts_not_host_specific_program_hash():
    r={'input_sha':'x','binary':'m','fct_sha':'sha','span_us':2}
    compare_sample(r,dict(r,binary='n'))
    with pytest.raises(ValueError):compare_sample(r,dict(r,fct_sha='other'))


def test_no_stale_reports():
    d=[dict(base='a',gain=1.25),dict(base='b',gain=1.1)]
    compare_rows(pd.DataFrame(d),d)
    with pytest.raises(AssertionError):compare_rows(pd.DataFrame(d),d[::-1])


def test_summary_uses_both_row_count_and_distinct_input_count():
    d=pd.read_csv(OUT/'shards_large.csv')
    row=next(pd.read_csv(OUT/'shards_receipts.csv').query("tag=='large'").itertuples())
    check_receipt(row,d)
    for field in ('records','unique','qps','net_bytes'):
        bad=row._replace(**{field:getattr(row,field)+1})
        with pytest.raises(ValueError):check_receipt(bad,d)


def test_cost_measurements_match_full_slow_layouts():
    d=pd.read_csv(OUT/'shards_large.csv')
    times=pd.read_csv(OUT/'shards_cost.csv').query('ranks==1024').copy()
    check_timing(d,times)
    for bad in (times.iloc[1:],pd.concat([times,times.iloc[:1]]),times.assign(seed=8),
                times.assign(median_cpu_us=float('inf')),times.assign(median_cpu_us=0)):
        with pytest.raises(ValueError):check_timing(d,bad)


def test_scaled_results_link_back_to_paired_times():
    from math import ceil
    doc=(OUT.parents[1]/'docs/shards_scale.md').read_text()
    frames=[pd.read_csv(OUT/f'shards_{t}.csv') for t in ('control','width','large')]
    time=pd.read_csv(OUT/'shards_cost.csv').groupby(['ranks','mapping']).median_cpu_us.median()
    for frame in frames:
        n=int(frame.ranks.iloc[0])
        wide=(n!=128)
        for count,group in frame.groupby('count'):
            d=group.pivot(index='seed',columns='mapping',values='span_us')
            if wide:
                fields=[str(n) if n<1000 else f'{n:,}',f'{count} / {group.leaves.iloc[0]}',str(len(d))]
                for baseline,m in [('plain','best'),('kitor','best'),('best','auto'),('eight','auto')]:
                    fields.append(f'{(1-d[m]/d[baseline]).mean()*100:.2f}%'.replace('-','−'))
                assert '| '+' | '.join(fields)+' |' in doc
            if n==1024:
                for s,r in d.iterrows():
                    row=' | '.join(f'{r[m]:.3f}' for m in ('plain','kitor','best','eight','auto'))
                    assert f'| {s} | {count} | {row} |' in doc
            if count==group.leaves.iloc[0]:
                diff=(d.best-d.auto).mean()
                rounds=ceil((time[n,'auto']-time[n,'best'])/diff)
                cpu=' | '.join(f'{time[n,k]/1000:.2f}' for k in ('best','auto','eight'))
                assert f'| {n:,} | {cpu} | {diff:.2f} | {rounds} |' in doc
