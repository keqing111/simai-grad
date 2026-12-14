// Members of lab::Replay. Cache visibility is refreshed only on completion.
using Tag = int64_t;
std::vector<std::vector<Tag>> keys, history;
int depth = 0, mode = 0;
static constexpr Bytes block_bytes() { return 512ULL * 1024; }
void install(int host, const std::vector<Tag>& seq) {
    auto& h = history.at(host);
    for (Tag key: seq) {
        h.erase(std::remove(h.begin(),h.end(),key),h.end());
        h.push_back(key);
        if (int(h.size())>depth) h.erase(h.begin());
    }
}
void init_live() {
    std::ifstream data("cache.txt");
    int warm, n;
    check(bool(data>>depth>>mode>>warm>>n) && depth>0 && mode>=0 && mode<=2 &&
          n==int(flows.size()) && warm>=0,"cache metadata");
    history.resize(hosts);
    keys.resize(n);
    for (int i=-warm; i<n; ++i) {
        int who, count;
        check(bool(data>>who>>count) && count>=0,"missing block row");
        std::vector<Tag> seq(count);
        for (auto& x:seq) check(bool(data>>x),"missing block");
        if (i<0) install(who,seq);
        else {
            check(who==-1 && flows.at(i).size/block_bytes()==seq.size(),"wrong prompt size");
            keys.at(i)=std::move(seq);
        }
    }
    std::string extra;
    check(!(data>>extra),"cache trailer");
}
void refresh(Flow& f) {
    Bytes best=f.size;
    for (auto& opt:f.options) {
        const auto& h=history.at(opt.dst);
        for (Tag x:keys.at(f.id)) {
            if (opt.size<=block_bytes() || std::find(h.begin(),h.end(),x)==h.end()) break;
            opt.size-=block_bytes();
        }
        best=std::min(best,opt.size);
    }
    if (mode) {
        Bytes limit=best+(mode==2 ? std::min(best/10,block_bytes()) : 0);
        auto& a=f.options;
        a.erase(std::remove_if(a.begin(),a.end(),[limit](const Offer& x){return x.size>limit;}),a.end());
    }
    f.select(f.options.front());
}
