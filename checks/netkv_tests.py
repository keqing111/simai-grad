"""Control for the configured per-source count saturation in the packet runner."""
from src.lab import ROOT,Fabric,Flow,Offer,simulate


def test_cap_changes_the_choice_but_does_not_change_physical_state(tmp_path):
    h=Fabric(2,4,2)
    stream=[Flow(0,0,4+j%4,65536) for j in range(40)]
    opts=(Offer(4,3200,1300),Offer(5,1600,4900))
    stream.append(Flow(0,0,4,3200,offers=opts))
    uncapped=simulate(tmp_path/'uncapped',h,stream,'netkv+ark',audit=True)
    capped=simulate(tmp_path/'capped',h,stream,'netkv+ark',binary=ROOT/'bin/SimAINetkv',audit=True)
    assert capped[-1]['tx_n']==uncapped[-1]['tx_n']==40
    assert (uncapped[-1]['dst'],capped[-1]['dst'])==(5,4)


def test_extra_variant_preserves_all_non_netkv_decisions(tmp_path):
    from src.fabric import Spec,demands
    s=Spec(hosts=16,choices=4,n=64,scale=1024)
    for k in ['ecmp','rack+social','joint+rescap','joint+social']:
        a=simulate(tmp_path/k/'base',s.fabric(),demands(s,73),k,seed=73,audit=True)
        b=simulate(tmp_path/k/'new',s.fabric(),demands(s,73),k,seed=73,audit=True,binary=ROOT/'bin/SimAINetkv')
        assert a==b
        for file in ('fct.txt','pfc.txt'):
            assert (tmp_path/k/'base'/file).read_bytes()==(tmp_path/k/'new'/file).read_bytes()
