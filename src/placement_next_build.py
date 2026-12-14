"""Build a fixed-path SimAI replay that prioritizes ACKs and verifies their queues."""
from .lab import ROOT
from .protect_build import replace_once, build_variant

DEST = ROOT/'runs/placement_next/compiler'
EXE = DEST/'SimAIPlacePriority'


def priority(routing,replay):
    hook = "        snapshot_routes();"
    replay = replace_once(replay,hook,hook+"""
        for (int i=hosts;i<hosts+leaves+spines;++i) {
            auto sw=DynamicCast<SwitchNode>(n.Get(i));
            check(sw!=nullptr,"non-switch in fabric");
            sw->SetAttribute("AckHighPrio",UintegerValue(1));
        }""")
    hook = "        if(ch.l3Prot!=0x11) return;"
    replay = replace_once(replay,hook,"""        if (ch.l3Prot==0xFC || ch.l3Prot==0xFD) {
            check(q==0,"non-priority ACK queue");
            ++self->control_packets;
        }
"""+hook)
    hook = "    int remaining=0;"
    replay = replace_once(replay,hook,hook+"\n    uint64_t control_packets=0;")
    hook = "        out.close();"
    replay = replace_once(replay,hook,hook+"""
        std::ofstream control("control_count.txt");
        control << control_packets << std::endl;
        control.close();""")
    return routing,replay


if __name__=='__main__':
    build_variant(DEST,EXE,priority,"placement_next")
