// Two-sided step barrier. Every QP of a new pair depends on the previous
// bidirectional exchanges at both participants, including the final ACKs.
bool pair_local=false;
std::vector<std::vector<Step>> at_rank;
std::vector<int> unlocked;
Ns last_flush=-1;
void flush_pairs() {
    // Process simultaneous ACKs together, in the original global flow order.
    check(now()>last_flush,"more completions after same-time dispatch");
    last_flush=now();
    std::sort(unlocked.begin(),unlocked.end());
    for(int id:unlocked) start(id);
    unlocked.clear();
}
void init_pairs() {
    check(policy=="fixed" && !lag && !service && !latency, "expected fixed paths");
    at_rank.resize(stages.size(),std::vector<Step>(hosts));
    for(const auto& f:flows) {
        check(f.job==0 && !f.gap && !f.start && f.options.size()==1,"bad exchange");
        auto& step=at_rank.at(f.step);
        step.at(f.src).ids.push_back(f.id);
        ++step.at(f.src).left;
        ++step.at(f.dst).left;
    }
    for(const auto& step:at_rank) for(const auto& f:step) {
        check(!f.ids.empty(),"missing sender");
        int peer=flows.at(f.ids.front()).dst;
        const auto& back=step.at(peer).ids;
        check(!back.empty(),"missing receiver");
        const int src=flows.at(f.ids.front()).src;
        for(int k:f.ids) check(flows.at(k).dst==peer,"multiple partners");
        for(int k:back) check(flows.at(k).dst==src,"asymmetric pair");
    }
}
void pair_done(const Flow& f) {
    auto& done=at_rank.at(f.step);
    for(int i:{f.src,f.dst}) {
        check(done.at(i).left>0,"extra completion");
        if(--done.at(i).left || size_t(f.step+1)==at_rank.size()) continue;
        const auto& next=at_rank.at(f.step+1);
        int j=flows.at(next.at(i).ids.front()).dst;
        if(done.at(j).left) continue;
        // Both endpoints are ready. Even for a repeated pair only the last
        // counter to reach zero can schedule its successors.
        if(unlocked.empty()) Simulator::ScheduleNow(&Replay::flush_pairs,this);
        for(int rank:{i,j})
            unlocked.insert(unlocked.end(),next.at(rank).ids.begin(),next.at(rank).ids.end());
    }
}
