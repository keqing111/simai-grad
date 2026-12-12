// Isolated replay variant. The job identifies the payload block. Row order
// gives each NIC's send and posted-receive order. No global step barrier.
std::vector<std::vector<int>> following;
std::vector<int> missing;
void fanout_init(int depth) {
    check(depth>=1 && depth<=64, "bad issue window");
    std::map<Key,int> copies;
    std::vector<std::vector<int>> sent_ids(hosts),recv_ids(hosts);
    following.resize(flows.size());
    missing.resize(flows.size());
    for(const auto& f:flows) {
        check(f.job>=0 && f.step==1+f.id && !f.start && !f.gap && f.dst!=0,"bad broadcast edge");
        std::set<int> need;
        if(f.src!=0) {
            auto parent=copies.find({f.job,f.src});
            check(parent!=copies.end() && flows[parent->second].size==f.size,"block not received");
            need.insert(parent->second);
        }
        check(copies.emplace(Key{f.job,f.dst},f.id).second,"duplicate delivery");
        for(auto ids:{&sent_ids.at(f.src),&recv_ids.at(f.dst)}) {
            if(int(ids->size())>=depth) need.insert(ids->at(ids->size()-depth));
            ids->push_back(f.id);
        }
        missing[f.id]=int(need.size());
        for(int i:need) following[i].push_back(f.id);
        if(need.empty()) Simulator::ScheduleNow(&Replay::start,this,f.id);
    }
}
void fanout_done(int id) {
    for(int child:following.at(id)) {
        check(missing[child]>0,"bad parent state");
        if(--missing[child]==0) Simulator::ScheduleNow(&Replay::start,this,child);
    }
}
