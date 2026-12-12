from pathlib import Path
import pytest


def test_only_location_changes():
    from src.mccl import shifted
    b=b'0 18 50Gbps 0.0005ms 0\r\n1 19 400Gbps 0.0005ms 0\r\n'
    assert shifted(b)==b'0 18 400Gbps 0.0005ms 0\r\n1 19 50Gbps 0.0005ms 0\r\n'
    with pytest.raises(ValueError):shifted(b+b)
    with pytest.raises(ValueError):shifted(shifted(b))


def test_log_and_exit_must_agree(tmp_path):
    from src.mccl import measured
    (tmp_path/'exit_code').write_text('0')
    ok='Found matching MSCCL XML algorithm: inputs/msccl/nccl/ring.xml\nAll messages finished. Stopping simulation at time 4271 ns\n'
    p=tmp_path/'run.log'
    p.write_text(ok)
    assert measured(tmp_path,True)==4271
    for text in (ok+'No matching MSCCL XML algorithm',ok+ok,ok.splitlines()[1],ok.splitlines()[0]):
        p.write_text(text)
        with pytest.raises(ValueError):measured(tmp_path,True)
    p.write_text(ok)
    (tmp_path/'exit_code').write_text('2')
    with pytest.raises(ValueError):measured(tmp_path,True)


def test_pairs_expanded_and_attribution():
    from src.mccl import expand
    r=dict(workload='ag-268435456_bytes',failure_type='failure_1',nccl_msccl_ns='111',
           simai_native_ns='111',status='PASS')
    assert list(expand('E1-equivalence',r))==[('nccl',111),('simai_native',111)]
    with pytest.raises(ValueError):list(expand('E1-equivalence',{**r,'simai_native_ns':'112'}))
    d=dict(schedule='msccl',status='SUCCESS',sim_time_ns='123',algorithm='mccl_reopt')
    assert list(expand('E3-mccl',d))==[('mccl_reopt',123)]
    with pytest.raises(ValueError):list(expand('E3-mccl',{**d,'schedule':'msccl+fallback'}))



def test_exact_xml_group_matching_including_gradient_repeats():
    from src.mccl import check_xml
    def hit(group,kind,file):
        return f'Found matching MSCCL XML algorithm for Group#{group} ({kind}): astra-sim-alibabacloud/inputs/msccl/{file}\n'
    log=''
    for op in ('AllGather','ReduceScatter'):
        log+=hit(0,'DP',f'nccl/priority-1/NCCL_{op}_128gpus_16nodes.xml')
        for group in range(3,67):log+=hit(group,'DP_EP',f'nccl/priority-0/NCCL_{op}_2gpus_2nodes_DPEP.xml')
    assert check_xml(log,'DeepSeek671B-grad','nccl')==130
    for modified in (log.replace('#3 ','#4 '),log.replace('AllGather','ReduceScatter'),
                     log[log.index('\n')+1:],log+log):
        with pytest.raises(ValueError):check_xml(modified,'DeepSeek671B-grad','nccl')
    sample=hit(0,'TP','mccl/failure_2/priority-9/MCCL_1x2x8_Fail2.xml')
    assert check_xml(sample,'a2a-2147483648_bytes','mccl_reopt',
                     'mccl/failure_2/priority-9/MCCL_1x2x8_Fail2.xml')==1
    with pytest.raises(ValueError):check_xml(sample,'a2a-2147483648_bytes','nccl')
    with pytest.raises(ValueError):check_xml(sample,'a2a-2147483648_bytes','simai_native')
