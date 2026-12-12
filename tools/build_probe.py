"""Build a separate ACK observer or mixed-traffic variant with verified SimAI flags.

This keeps test instrumentation out of the scheduling binary. Build the base
target with tools/build.sh first. All transformations are under build/observer.
"""
from pathlib import Path
import argparse,subprocess,shlex

root=Path(__file__).resolve().parents[1]
sim=root/'build/verified/simulation'
cli=argparse.ArgumentParser()
cli.add_argument('--mixed',action='store_true')
mixed=cli.parse_args().mixed
variant='mixed' if mixed else 'observer'
exe='SimAIMixed' if mixed else 'SimAIObserver'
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


if not mixed:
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
