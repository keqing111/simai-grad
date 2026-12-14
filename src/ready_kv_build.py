"""Use 256 simulated bytes per input token with the existing online LRU."""
from .lab import ROOT
from .protect_build import replace_once, build_variant
from .live_build import controller as online

RAW = ROOT/'runs/ready_kv'
EXE = RAW/'compiler/SimAIReadyKV'


def controller(routing,replay):
    routing,replay = online(routing,replay)
    return routing,replace_once(replay,'return 512ULL * 1024;', 'return 512ULL * 256;')


if __name__=='__main__':
    build_variant(EXE.parent,EXE,controller,'ready_kv')
