"""Holdout mechanism test. Route and observe ACKs on the actual SimAI switch links."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace

from .mixed import Mix, shared_inputs
from .protect import FAB, RAW
from .protect_build import build_variant, controller, replace_once
from .study import execute, parallel

DEST = RAW / 'ackcompiler'
EXE = DEST / 'SimAIProtectAck'
CASES = ((2, 55), (2, 35), (2, 75), (1, 55))
SEEDS = tuple(range(16501, 16507))
POLICIES = tuple(f'{ack}-{guard}' for guard in ('static', 'fit', 'pin')
                 for ack in ('base', 'both', 'prio')) + (
                     'train-static', 'kv-static', 'both-idle', 'both-fit-rack')
REFS = ('base-iso', 'both-iso', 'prio-iso')


def with_ack(routing, replay):
    routing, replay = controller(routing, replay)
    hook = '    auto sep=policy.find('
    routing = replace_once(routing, hook, '''    auto cut=policy.find('-');
    ack_mode=policy.substr(0,cut);
    check(cut!=std::string::npos && (ack_mode=="base" || ack_mode=="both" || ack_mode=="train" ||
          ack_mode=="kv" || ack_mode=="prio"),"ACK mode required");
    policy=policy.substr(cut+1);
''' + hook)
    hook = '        snapshot_routes();'
    replay = replace_once(replay, hook, hook + """
        if(ack_mode=="prio") for(int i=hosts; i<hosts+leaves+spines; ++i) {
            auto sw=DynamicCast<SwitchNode>(n.Get(i));
            check(sw!=nullptr,"non-switch in fabric");
            sw->SetAttribute("AckHighPrio",UintegerValue(1));
        }""")
    hook = '    int path=-1, port=0, observed=-1, fallback=0;'
    replay = replace_once(replay, hook, hook + '''
    int ack_path=-1, ack_seen=-1, ack_q=-1, probes=0;
    uint64_t acks=0, nacks=0;''')
    hook = '    void pick_port(Flow& f, int target) {'
    replay = replace_once(replay, hook, '''    std::string ack_mode;
    std::unordered_map<uint64_t,int> qp_id;
    int reverse_path(int src,int dst,int port) const {
        int sw=hosts+leaf(dst);
        uint32_t buf[3]={serverAddress[dst].Get(),serverAddress[src].Get(),
                         uint32_t(100) | (uint32_t(port)<<16)};
        size_t i=HostEcmpHash(reinterpret_cast<uint8_t*>(buf),12,sw)%spines;
        return spine_ids[(size_t(leaf(dst))*hosts+src)*spines+i];
    }
''' + hook)
    hook = '                f.port=p; f.path=path;'
    replay = replace_once(replay, hook, '''                int rev=reverse_path(f.src,f.dst,p);
                bool pair=ack_mode=="both" || (ack_mode=="train" && f.job>=0) ||
                          (ack_mode=="kv" && f.job<0);
                if(pair && rev!=path) continue;
                f.ack_path=rev; f.probes=d+1;
                check(qp_id.emplace(key,f.id).second,"reused ACK tuple");
''' + hook)
    hook = '        if(ch.l3Prot!=0x11) return;'
    replay = replace_once(replay, hook, '''        if(ch.l3Prot==0xFC || ch.l3Prot==0xFD) {
            uint64_t key=(uint64_t((ch.dip>>8)&65535)<<32) |
                         (uint64_t((ch.sip>>8)&65535)<<16) | uint64_t(ch.ack.dport);
            auto& f=self->flows.at(self->qp_id.at(key));
            check(ch.ack.sport==100 && f.ack_path==spine,"wrong ACK path");
            check((q==0)==(self->ack_mode=="prio"),"incorrect ACK priority");
            f.ack_seen=spine; f.ack_q=q;
            if(ch.l3Prot==0xFC) ++f.acks; else ++f.nacks;
            return;
        }
''' + hook)
    replay = replace_once(replay, '<<f.external<<', '''<<f.external<<','<<f.ack_path<<','<<f.ack_seen<<','
           <<f.acks<<','<<f.nacks<<','<<f.ack_q<<','<<f.probes<<''')
    replay = replace_once(replay, 'estimate_ns,external_ns',
                          'estimate_ns,external_ns,ack_path,ack_seen,acks,nacks,ack_q,probes')
    return routing, replay


def trials():
    return [(jobs, rate, seed, p) for jobs, rate in CASES for seed in SEEDS
            for p in ((REFS if rate == 55 else ()) + POLICIES)]


def setup(jobs, rate, seed, policy):
    if (jobs, rate, seed, policy) not in trials():
        raise ValueError('outside the registered ACK design')
    work = RAW / f'ack-j{jobs}-r{rate}-s{seed}-{policy}'
    mix = Mix(jobs=jobs, n=288, scale=512, load=rate / 100, train_bytes=2**20, iters=28)
    if policy in REFS:
        mix = replace(mix, shift_ns=2_000_000_000)
    ack, guard, *decoder = policy.split('-')
    mode = f'{ack}-{"pin" if guard == "iso" else guard}-{decoder[0] if decoder else "joint"}+social'
    return work, mix, shared_inputs(mix, seed), EXE, mode


def packet_run(jobs, rate, seed, policy):
    work, mix, flows, binary, mode = setup(jobs, rate, seed, policy)
    record = execute(work, FAB, flows, mode, seed, binary=binary, audit=True, timeout=600)
    return dict(**asdict(mix), seed=seed, policy=policy, mode=mode,
                input_sha=record['input_sha'], elapsed_s=record['elapsed_s'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', action='store_true', help='Compile the isolated entry point and exit')
    parser.add_argument('--workers', type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    if args.build:
        build_variant(DEST, EXE, with_ack, 'protect_ack')
    elif not EXE.exists():
        parser.error('Run python3 -m src.protect_ack --build first')
    else:
        parallel(trials(), packet_run, args.workers, RAW / 'ack-completed.csv')
