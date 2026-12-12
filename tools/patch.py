"""Generate an additional SimAI entry point. Never patch the original checkout."""
from pathlib import Path
import sys

src = Path(sys.argv[1]) / 'astra-sim-alibabacloud/astra-sim/network_frontend/ns3'
dst = Path(sys.argv[2]) / 'scratch'
def write(name, value):
    p = dst / name
    if not p.exists() or p.read_text() != value:
        p.write_text(value)

def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'SimAI source drift: {old}')
    return s.replace(old, new)

# Keep the same packet backend and sender. Pass completion to the workload
# driver instead of a waiting AstraSim workload. A Sys object is not needed.
e = (src / 'entry.h').read_text()
e = e.replace('AstraSim::Sys::boostedTick()', 'Simulator::Now().GetNanoSeconds()')
e = replace(e, 'void qp_finish(FILE *fout, Ptr<RdmaQueuePair> q) {',
            'void replay_done(int, int, uint64_t, int, uint16_t, int64_t);\nvoid send_finish(FILE*, Ptr<RdmaQueuePair>);\n'
            'void qp_finish(FILE *fout, Ptr<RdmaQueuePair> q) {')
e = replace(e, 'notify_receiver_receive_data(sid, did, notify_size, flowTag);',
            'replay_done(sid, did, notify_size, flowTag.tag_id, q->sport, q->startTime.GetNanoSeconds());')
# SimAI's send-side heuristic tests 60 < packet size < 9000. It cannot
# distinguish an exact MTU multiple from a non-final packet. Our replay never
# advances on local transmit. Retire both endpoints once, at the final ACK.
e = replace(e, 'SetupNetwork(qp_finish,send_finish);',
            'SetupNetwork(qp_finish, +[](FILE*, Ptr<RdmaQueuePair>){});')
e = replace(e, 'uint64_t base_rtt = pairRtt[sid][did]',
            'send_finish(fout,q);\n  uint64_t base_rtt = pairRtt[sid][did]')
# Correct only the diagnostic baseline column (>2 GiB), never used as the measured FCT.
e = replace(e, 'uint32_t total_bytes =', 'uint64_t total_bytes =')
e = replace(e, 'total_bytes * 8000000000lu / b',
            '(uint64_t)(((__uint128_t)total_bytes * 8000000000lu) / b)')
write('replay_entry.h', e)
a = (src / 'AstraSimNetwork.cc').read_text()
a = replace(a,'#include "entry.h"','#include "replay_entry.h"')
a = a[:a.index('struct user_param {')]
# Use the actual switch hash routine at the host to find a suitable port.
# The host copy does not change forwarding or switch layout.
sw=(Path(sys.argv[2])/'src/point-to-point/model/switch-node.cc').read_text()
hash_impl = sw[sw.index('uint32_t SwitchNode::EcmpHash('):sw.index('void SwitchNode::SetEcmpSeed(')]
hash_impl = hash_impl.replace('SwitchNode::EcmpHash(', 'HostEcmpHash(')
write('SimAIReplay.cc', a + hash_impl + '\n#include "replay.h"\nint main(int argc, char **argv) { return replay_main(argc, argv); }\n')
