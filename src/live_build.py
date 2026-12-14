"""Build an isolated SimAIReplay variant for completion-driven prefix caches."""
from .lab import ROOT
from .protect_build import build_variant, replace_once

DEST = ROOT/'runs/live/compiler'
EXE = DEST/'SimAILive'


def controller(routing,replay):
    hook = (ROOT/'src/live.inc').read_text()
    replay = replace_once(replay,'    #include "routing.h"',hook+'\n    #include "routing.h"')
    replay = replace_once(replay,'        snapshot_routes();','        snapshot_routes(); init_live();')
    replay = replace_once(replay,'f.finish=now();','f.finish=now(); install(f.dst,keys.at(id));')
    routing = replace_once(routing,'pick_port(f,choose(f));','refresh(f); pick_port(f,choose(f));')
    return routing,replay


if __name__=='__main__':
    build_variant(DEST,EXE,controller,'live')
