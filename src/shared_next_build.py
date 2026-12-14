"""Private SimAI target for sequential, decoder-locked KV fragments."""
from .lab import ROOT
from .protect_ack import with_ack
from .protect_build import replace_once, build_variant

DEST = ROOT/'runs/shared_next/compiler'
EXE = DEST/'SimAISharedNext'


def controller(routing, replay):
    routing, replay = with_ack(routing, replay)
    routing = replace_once(routing, 'int job=s.first.first;',
        'int job=s.first.first; if (job>=8) continue;')
    routing = replace_once(routing, 'f.job>=0 ? f.job : choose(f)',
        'f.job>=0 && f.job<8 ? f.job : choose(f)')
    replay = replace_once(replay, '            barrier(f.job,',
        '            if(f.job<8) barrier(f.job,')
    hook = '                const auto& g=flows.at(j);'
    replay = replace_once(replay, hook, '''                auto& g=flows.at(j);
                if (f.job>=8) {
                    // All fragments use the destination chosen for the first QP.
                    auto it=std::find_if(g.options.begin(),g.options.end(),
                                         [&f](const Offer& x){return x.dst==f.dst;});
                    check(it!=g.options.end(),"missing decoder for continuation");
                    Offer keep=*it;
                    g.options.assign(1,keep);
                    g.select(keep);
                }''')
    return routing,replay


if __name__=='__main__':
    build_variant(DEST,EXE,controller,'shared_next')
