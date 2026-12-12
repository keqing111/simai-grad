"""Build separate diagnostic and paper comparison variants with verified SimAI flags.

This keeps test instrumentation out of the scheduling binary. Build the base
target with tools/build.sh first. Each variant lives in a separate build subdirectory.
"""
from pathlib import Path
import argparse,subprocess,shlex

root=Path(__file__).resolve().parents[1]
sim=root/'build/verified/simulation'
cli=argparse.ArgumentParser()
mode=cli.add_mutually_exclusive_group()
mode.add_argument('--mixed',action='store_true')
mode.add_argument('--comparison',action='store_true')
mode.add_argument('--step',action='store_true')
mode.add_argument('--fair',action='store_true')
mode.add_argument('--release',action='store_true')
mode.add_argument('--netkv',action='store_true')
mode.add_argument('--fanout',action='store_true')
mode.add_argument('--pair',action='store_true')
opt=cli.parse_args()
variant=next((name for name,flag in vars(opt).items() if flag),'observer')
exe='SimAI'+variant.title()
dest=root/'build'/variant
dest.mkdir(parents=True,exist_ok=True)
build=sim/'cmake-cache'
scratch=sim/'scratch'
for header in ['replay.h','routing.h']:
    if (scratch/header).read_bytes()!=(root/'src'/header).read_bytes():
        raise ValueError('Stale base. Run tools/build.sh first.')
cc='SimAIReplay.cc'
(dest/cc).write_bytes((scratch/cc).read_bytes())
(dest/'replay.h').write_bytes((scratch/'replay.h').read_bytes())
routing=(scratch/'routing.h').read_text()
def once(s,old,new):
    if s.count(old)!=1:raise ValueError(f'Unexpected replay layout for {old}')
    return s.replace(old,new)


if opt.pair:
    replay=(scratch/'replay.h').read_text()
    hook='    #include "routing.h"'
    replay=once(replay,hook,hook+'\n'+(root/'src/pair.inc').read_text())
    replay=once(replay,'init_policy(argc,argv);','''check(argc==8,"barrier flag required");
        check(std::string(argv[7])=="0" || std::string(argv[7])=="1","invalid barrier");
        pair_local=std::string(argv[7])=="1";
        init_policy(7,argv);''')
    replay=once(replay,'        remaining=flows.size();',
                '        if(pair_local) init_pairs();\n        remaining=flows.size();')
    replay=once(replay,'        if(f.job>=0 && --stages',
                '        if(pair_local) pair_done(f);\n        else if(f.job>=0 && --stages')
    (dest/'replay.h').write_text(replay)
elif opt.fanout:
    replay=(scratch/'replay.h').read_text()
    replay=once(replay,'    #include "routing.h"', '    #include "routing.h"\n'+
                (root/'src/fanout.inc').read_text())
    replay=once(replay,'init_policy(argc,argv);','check(argc==8,"issue depth required"); init_policy(7,argv);')
    def section(text,start,stop,body):
        left=text.index(start)
        right=text.index(stop,left)
        return text[:left]+body+text[right:]
    replay=section(replay,'        if(f.job>=0 && --stages','        if(--remaining',
                   '        fanout_done(id);\n')
    replay=section(replay,'            if(f.job>=0) {','        remaining=flows.size();',
                   '        }\n        check(input.eof() && !flows.empty(),"empty traffic");\n')
    replay=section(replay,'        for(const auto& x:flows) if(!x.step)','        Simulator::Run();',
                   '        fanout_init(std::stoi(argv[7]));\n')
    (dest/'replay.h').write_text(replay)
elif opt.netkv:
    # NetKV §V.C. Apply the default cap to the estimator only.
    # The actual link state and the flow counters used for routing are not clipped.
    routing=once(routing,'if(receiver=="netkv") score+=load(tx(f.src),d.size,"count");',
                  '''if(receiver=="netkv") {
            const auto& origin=tx(f.src);
            score+=8.*d.size*(1.+std::min<size_t>(16,origin.ids.size()))/origin.rate;
        }''')
elif opt.release:
    routing='bool literal_release=false, track_live=false;\n'+routing
    hook='    auto split=policy.find('
    routing=once(routing,hook,'''    literal_release=policy=="ark_literal";
    track_live=policy=="ark_live";
    if(literal_release || track_live) {
        check(leaves==2 && !lag && !latency && !service,"requires two leaves and ideal control");
        policy="ark";
    }
'''+hook)
    hook='    auto& table=booked[domain(f)];'
    routing=once(routing,hook,'''    if(track_live) {
        // In the two-leaf experiment every source is attached to leaf 0.
        check(leaf(f.src)==0 && leaf(f.dst)==1,"expected one P and one D leaf");
        for(int k=0;k<spines;++k) if(up(f.src,k).ids.empty()) return k;
        f.fallback=1;
        return random(f.id,1)%spines;
    }
'''+hook)
    hook='    if(pair_table() && !f.fallback) {'
    routing=once(routing,hook,'''    if(track_live) return;
    if(literal_release) {booked.at(domain(f)).at(f.path)=-1;return;}
'''+hook)
elif opt.fair:
    # Divide ideal holding costs by original payload. The new flow's size is
    # common to all candidates, so multiply every term by it to keep ns units.
    routing='bool slowdown_cost=false;\n'+routing
    hook='    check(receiver=="first" ||'
    routing=once(routing,hook,'''    if(policy=="fair") {
        check(!service && !lag && !latency,"slowdown check uses ideal control");
        slowdown_cost=true;
        policy="social";
    }
'''+hook)
    hook='    pick_port(f,choose(f));'
    routing=once(routing,hook,'''    if(slowdown_cost) for(const auto& d:f.options)
        check(d.size==f.size && !d.penalty,"requires equal payload and no compute penalty");
'''+hook)
    routing=once(routing,'v.others+=flows[i].impact;',
                 'v.others+=flows[i].impact*(slowdown_cost?double(d.size)/flows[i].size:1.);')
elif opt.step:
    # Match two complete histories and change only the last admission rule.
    # Neither of the base methods has an ARK reservation owner to release.
    routing='bool change_last=false;\n'+routing
    hook='    auto split=policy.find('
    routing=once(routing,hook,'''    change_last=policy.rfind("step-",0)==0;
    check(change_last || policy.rfind("base-",0)==0,"step needs prefix");
    policy=policy.substr(5);
    check((policy=="count" || policy=="rack+social") && !lag && !service && !latency,
          "unsupported history");
'''+hook)
    hook='    pick_port(f,choose(f));'
    routing=once(routing,hook,'''    if(change_last && size_t(id)+1==flows.size()) {
        check(f.job<0,"no stage dependencies");
        if(policy=="count") policy="rescap";
        else receiver="joint";
    }
'''+hook)
elif opt.comparison:
    hook='    check(receiver=="first" ||'
    routing=once(routing,hook,'''    if(policy.size()>4 && policy.substr(policy.size()-4)=="_ack") {
        explicit_ack=true;
        policy.resize(policy.size()-4);
        check(!service && !lag && !latency,"ACK baseline needs ideal timing");
    }
'''+hook)
    routing=once(routing,'return policy=="count" ||','return policy=="bwrh" || policy=="bwrhf" || policy=="count" ||')
    routing=once(routing,'double remaining_work(int i) {',
                 (root/'src/bwr.inc').read_text()+'''
double remaining_work(int i) {
    if(explicit_ack) return ack_left(i);''')
    hook='            if(detailed) cost=social_cost(f.src,d,k);'
    routing=once(routing,hook,'''            if(policy=="bwrh" || policy=="bwrhf") cost.finish=bwr_value(f.src,d,k);
            else if(detailed) cost=social_cost(f.src,d,k);''')
elif not opt.mixed:
    instrument=(root/'src/observe.inc').read_text()
    hook='    if(latency) Simulator::Schedule('
    routing=instrument+'\n'+once(routing,hook,'    observe(f);\n'+hook)
else:
    # Background jobs always use unmodified ECMP. Only their visibility to
    # the foreground controller changes. The packet network sees all traffic.
    routing='bool background_known=false;\n'+routing
    hook='    auto split=policy.find('
    routing=once(routing,hook,'''    check(service==0 && latency==0 && lag==0,"mixed mode uses ideal timing");
    background_known=policy.rfind("known-",0)==0;
    check(background_known || policy.rfind("blind-",0)==0,"mixed mode needs visibility flag");
    policy=policy.substr(6);
'''+hook)
    routing=once(routing,'    pick_port(f,choose(f));','''    if(f.job>=0) {
        pick_port(f,-1);
        if(!background_known){issue(id);return;}
    } else pick_port(f,choose(f));''')
    hook='    tx(f.src).remove(f);'
    routing=once(routing,hook,'    if(f.job>=0 && !background_known) return;\n'+hook)
    routing=once(routing,'if(pair_table() && !f.fallback)', 'if(f.job<0 && pair_table() && !f.fallback)')
(dest/'routing.h').write_text(routing)
commands=subprocess.check_output(['ninja','-t','commands','scratch_SimAIReplay'],cwd=build,text=True)
cmd,=[shlex.split(x) for x in commands.splitlines() if x.endswith('/'+cc)]
link,=[shlex.split(x) for x in commands.splitlines() if cc+'.o -o' in x]
obj=cmd[cmd.index('-o')+1]
assert cmd[-2:]==['-c',str(scratch/cc)]
cflags=cmd[:cmd.index('-MD')]
assert link[:2]==[':','&&'] and link[-2:]==['&&',':']
link=link[2:-2]
link[link.index(obj)]=str(dest/'probe.o')
link[link.index('-o')+1]=str(root/'bin'/exe)
subprocess.run([*cflags,'-iquote',str(scratch),'-c',str(dest/cc),'-o',str(dest/'probe.o')],check=True,cwd=build)
subprocess.run(link,check=True,cwd=build)
