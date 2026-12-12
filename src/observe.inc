// Test instrumentation, compiled in bin/SimAIObserver only. Run immediately
// after a decision. Its functions cannot modify any flow or controller state.
void observe(const Flow& incoming) {
    static std::ofstream samples("samples.csv");
    if(!samples.tellp())
        samples<<"observer,old,ns,bytes,ack,sent,left_estimate,sharing\n"<<std::setprecision(14);
    const auto time=now();
    for(int h=0;h<hosts;++h) for(int i:tx(h).ids) {
        if(i==incoming.id) continue;
        const auto& f=flows[i];
        auto driver=n.Get(f.src)->GetObject<RdmaDriver>();
        auto q=driver->m_rdma->GetQp(serverAddress[f.dst].Get(),f.port,3);
        // A QP admitted earlier at this timestamp may not have started.
        Bytes ack=0,sent=0;
        if(q) {
            check(q->sport==f.port && q->m_size==f.size,"wrong probe QP");
            ack=q->snd_una; sent=q->snd_nxt;
        } else if(f.finish>=0) {
            ack=sent=f.size;
        } else {
            check(time<=f.ready+latency+service,"missing active QP");
        }
        double progress=std::min(tx(f.src).value(time)-f.at_tx,rx(f.dst).value(time)-f.at_rx);
        if(f.path>=0) progress=std::min({progress,up(f.src,f.path).value(time)-f.at_up,
                                      down(f.dst,f.path).value(time)-f.at_down});
        double left=std::max(1.,f.size-std::max(0.,progress));
        bool same=f.path>=0 && f.path==incoming.path;
        int flags=(f.src==incoming.src?1:0)+(f.dst==incoming.dst?2:0)+
                  (same && leaf(f.src)==leaf(incoming.src)?4:0)+
                  (same && leaf(f.dst)==leaf(incoming.dst)?8:0);
        samples<<incoming.id<<','<<i<<','<<time<<','<<f.size<<','<<ack<<','<<sent
               <<','<<left<<','<<flags<<'\n';
    }
}
