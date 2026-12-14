"""Instrument only ambiguous admission/completion ties in the FIFO control."""
from .protect_build import replace_once, build_variant
from .ready_kv_build import RAW,controller as original

TARGET = RAW/'order/SimAIReadyKVOrder'


def instrument(routing,replay):
    routing,replay = original(routing,replay)
    routing = replace_once(routing,'void admit(int id) {',
        'std::vector<int> callback_order;\nvoid admit(int id) {\n    callback_order.push_back(id+1);')
    replay = replace_once(replay,'f.finish=now();','callback_order.push_back(-id-1); f.finish=now();')
    replay = replace_once(replay,'        out.close();',
        '        out.close();\n        std::ofstream eventfile("event_order.txt");\n'
        '        for(int x:callback_order) eventfile<<x<<"\\n";')
    return routing,replay


if __name__=='__main__':
    build_variant(TARGET.parent,TARGET,instrument,'ready_kv_order')
