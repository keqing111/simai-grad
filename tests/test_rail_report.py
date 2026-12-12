import pandas as pd
import pytest
from src.rail_report import brief,diagram
from xml.etree import ElementTree as ET


def test_comparisons_use_only_enumerated_rails():
    f=pd.DataFrame([dict(collective=c,rail=k,service=mode,remapped_ns=5000000+k,
                         stale_ns=40000000,healthy_ns=39000000,ratio_to_native_location=1+k/5000000)
                    for c in ['ag','a2a'] for k in range(1,8)
                    for mode in (['LIFO','FIFO'] if k==1 else ['LIFO'])])
    x=brief(f)
    assert x['ag']['wins']==7 and x['a2a']['worst_ppm']==pytest.approx(1.4)
    assert x['ag']['stale_us']==40000 and x['ag']['new_us']==5000.004
    assert ET.fromstring(diagram(x)).tag.endswith('svg')
    with pytest.raises(ValueError):brief(f.iloc[1:])
