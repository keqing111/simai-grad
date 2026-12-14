"""Build a private scheduling variant with the exact SimAIReplay object/link commands."""
from __future__ import annotations

import shlex
import subprocess

from .lab import ROOT
from .study import sha

DEST = ROOT / 'runs/protect/compiler'
EXE = DEST / 'SimAIProtect'


def replace_once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f'Expected a single insertion point for {old!r}')
    return src.replace(old, new)


def controller(routing, replay):
    """Configure one reserved spine per job and track the next announced launch."""
    routing = '''std::string guard;
std::vector<Ns> until;  // -1 free, 0 training, positive announced end of compute gap
void begin_training() {
    until.assign(spines, -1);
    for (const auto& s: stages) {
        int job=s.first.first;
        check(job>=0 && job<spines-1,"one ordinary path must remain");
        until.at(job)=0;
    }
}
void barrier(int job, const Step* next) {
    // Invoked only on actual completion of the last QP in a training round.
    if (!next) {until.at(job)=-1; return;}
    Ns gap=flows.at(next->ids.at(0)).gap;
    until.at(job)=gap>0?now()+gap:0;
}
''' + routing
    hook = '    auto split=policy.find('
    routing = replace_once(routing, hook, '''    auto sep=policy.find('-');
    check(sep!=std::string::npos && !latency && !service && !lag,"guard mode required");
    guard=policy.substr(0,sep);
    check(guard=="pin" || guard=="static" || guard=="idle" || guard=="fit","invalid guard");
    policy=policy.substr(sep+1);
''' + hook)
    hook = '            Score score{cost.finish+cost.others'
    routing = replace_once(routing, hook, '''            if (k>=0 && guard!="pin" && until.at(k)>=0) {
                if (guard=="static" || decision>=until.at(k)) continue;
                if (guard=="fit" && cost.finish+5000>until.at(k)-decision) continue;
            }
''' + hook)
    routing = replace_once(routing, '    pick_port(f,choose(f));',
                           '    pick_port(f,f.job>=0 ? f.job : choose(f));')
    hook = '            if(next!=stages.end()) for(int j: next->second.ids) {'
    replay = replace_once(replay, hook,
                          '            barrier(f.job,next==stages.end()?nullptr:&next->second);\n' + hook)
    replay = replace_once(replay, '        remaining=flows.size();',
                          '        begin_training();\n        remaining=flows.size();')
    return routing, replay


def build_variant(DEST, EXE, controller, name):
    """Compile the two headers returned by controller into a private SimAI target."""
    sim = ROOT / 'build/verified/simulation'
    scratch = sim / 'scratch'
    cache = sim / 'cmake-cache'
    DEST.mkdir(parents=True, exist_ok=True)
    for header in ('routing.h', 'replay.h'):
        if sha(scratch / header) != sha(ROOT / 'src' / header):
            raise ValueError('Stale scratch header. Run tools/build.sh first.')
    routing, replay = controller((scratch / 'routing.h').read_text(), (scratch / 'replay.h').read_text())
    cc = 'SimAIReplay.cc'
    (DEST / cc).write_bytes((scratch / cc).read_bytes())
    (DEST / 'routing.h').write_text(routing)
    (DEST / 'replay.h').write_text(replay)
    cmds = subprocess.check_output(['ninja', '-t', 'commands', 'scratch_SimAIReplay'],
                                   cwd=cache, text=True).splitlines()
    cmd, = (shlex.split(x) for x in cmds if x.endswith('/' + cc))
    link, = (shlex.split(x) for x in cmds if cc + '.o -o' in x)
    if cmd[-2:] != ['-c', str(scratch / cc)] or link[:2] != [':', '&&'] or link[-2:] != ['&&', ':']:
        raise ValueError('SimAI build command changed')
    obj = cmd[cmd.index('-o') + 1]
    link = link[2:-2]
    link[link.index(obj)] = str(DEST / f'{name}.o')
    link[link.index('-o') + 1] = str(EXE)
    flags = cmd[:cmd.index('-MD')]
    subprocess.run([*flags, '-iquote', str(scratch), '-c', str(DEST / cc),
                    '-o', str(DEST / f'{name}.o')], check=True, cwd=cache)
    subprocess.run(link, check=True, cwd=cache)
    print('Built', EXE, sha(EXE))


def build():
    build_variant(DEST, EXE, controller, 'protect')


if __name__ == '__main__':
    build()
