// Members of lab::Replay. All topology, rate and demand inputs are causal.
// Every access link has two independent directions. A spine label alone does
// not identify the contended resource across several communicating rack pairs.
struct Link {
    int rate=0;
    std::set<int> ids;
    Bytes bytes=0;
    // Virtual equal-share service in bytes, updated at flow events only.
    Ns last=0;
    double clock=0;
    double value(Ns t) const {
        return ids.empty()?clock:clock+double(t-last)*rate/(8*ids.size());
    }
    void tick() {
        Ns t=now();
        clock=value(t); last=t;
    }
    void add(const Flow& f) {
        tick();
        check(ids.insert(f.id).second,"duplicate membership");
        bytes+=f.size;
    }
    void remove(const Flow& f) {
        tick();
        check(ids.erase(f.id)==1 && bytes>=f.size,"invalid membership");
        bytes-=f.size;
    }
};
std::vector<Link> links;
std::vector<Ns> cpu;
std::vector<int> touched;
Ns decision=0;
std::string receiver="first";
Ns latency=0,lag=0,service=0,next_free=0;
Link& tx(int s){return links.at(s);}
Link& rx(int d){return links.at(hosts+d);}
Link& up(int s,int k){return links.at(hosts*2+leaf(s)*spines+k);}
Link& down(int d,int k){return links.at(hosts*2+(leaves+leaf(d))*spines+k);}

void init_policy(int argc,char** argv) {
    if(argc>7) latency=std::stoll(argv[7]); // Admission to NIC launch.
    if(argc>8) lag=std::stoll(argv[8]);     // Delay of completion feedback.
    if(argc>9) service=std::stoll(argv[9]); // Serialized decision server.
    check(argc<11 && latency>=0 && service>=0 && lag>=0,"bad control timing");
    auto split=policy.find('+');
    if(split!=std::string::npos) {
        receiver=policy.substr(0,split);
        policy=policy.substr(split+1);
    }
    check(receiver=="first" || receiver=="jsq" || receiver=="netkv" ||
          receiver=="joincap" || receiver=="rack" || receiver=="joint","unknown endpoint policy");
    check(receiver!="joint" || cost_policy(),
          "joint allocation needs a link cost");
    links.resize(2*hosts+2*leaves*spines);
    std::ifstream topo("topo.txt");
    std::string line,speed,delay,err;
    std::getline(topo,line); std::getline(topo,line);
    int a,b;
    while(topo>>a>>b>>speed>>delay>>err) {
        check(speed.find("Gbps")!=std::string::npos,"expected Gbps rates");
        int rate=std::stoi(speed);
        if(a<hosts) tx(a).rate=rx(a).rate=rate;
        else {
            int h=(a-hosts)*per_leaf, k=b-hosts-leaves;
            up(h,k).rate=down(h,k).rate=rate;
        }
    }
    for(const auto& r:links) check(r.rate>0,"missing link speed");
}
Key domain(const Flow& f) const {
    return policy=="ark_global"?Key{0,0}:Key{leaf(f.src),leaf(f.dst)};
}
bool pair_table() const {
    return policy=="ark" || policy=="ark_global" || policy=="ark_rand";
}
int reserved(Flow& f) {
    auto& table=booked[domain(f)];
    if(table.empty()) table.assign(spines,-1);
    int best=-1;
    for(int k=0;k<spines;++k) if(table[k]<0) {
        if(best<0 || random(f.id,100+k)<random(f.id,100+best)) best=k;
        if(policy!="ark_rand") break;
    }
    if(best<0) {
        f.fallback=1;
        return random(f.id,1)%spines;
    }
    table[best]=f.id;
    return best;
}
// B in bytes and C in Gbit/s yield nanoseconds after multiplying by 8.
// cap truncates each admitted size at B. Only admission and ACK events
// change the estimate. It never observes future completion times.
bool cost_policy() const {
    return policy=="count" || policy=="cap" || policy=="work" ||
           policy=="rescap" || policy=="reswork" || policy=="social" || policy=="socialcap" ||
           policy=="self" || policy=="repeat";
}
double remaining_work(int i) {
    Flow& f=flows[i];
    Ns t=decision;
    if(t==f.sample) return f.work_left;
    double done=std::min(tx(f.src).value(t)-f.at_tx,rx(f.dst).value(t)-f.at_rx);
    if(f.path>=0) done=std::min({done,up(f.src,f.path).value(t)-f.at_up,
                                down(f.dst,f.path).value(t)-f.at_down});
    f.sample=t;
    // The exact progress of a live flow is unknown. Do not turn a live
    // reservation into an empty port, even if its estimated service exceeds B.
    f.work_left=std::max(1.,double(f.size)-std::max(done,0.));
    return f.work_left;
}
double load(const Link& r,Bytes size,const std::string& kind) {
    double demand=size;
    if(kind=="cap") {
        for(int id:r.ids) demand+=std::min(size,flows[id].size);
    } else if(kind=="rescap" || kind=="reswork") {
        for(int i:r.ids) {
            double w=remaining_work(i);
            demand+=kind=="rescap"?std::min(double(size),w):w;
        }
    } else if(kind=="work") demand+=r.bytes;
    else demand*=1+r.ids.size();
    return 8*demand/r.rate;
}
// Under processor sharing a new flow delays an incumbent on one link by
// at most min(B,R)/C in the no-arrival, no-idling ideal. Count each shared
// incumbent once, using its largest common-link delay as a network heuristic.
struct Burden {double finish=0,others=0,sum=0;};
Burden social_cost(int src,const Offer& d,int k) {
    Burden v;
    bool static_size=policy=="socialcap";
    bool external=policy!="self", repeat=policy=="repeat";
    auto add=[&](const Link& r) {
        double t=8.*d.size/r.rate;
        for(int i:r.ids) {
            double rem=static_size?flows[i].size:remaining_work(i);
            double dt=std::min(double(d.size),rem)*8./r.rate;
            t+=dt;
            if(!external) continue;
            if(repeat){v.others+=dt; continue;}
            auto& impact=flows[i].impact;
            if(!impact) touched.push_back(i);
            impact=std::max(impact,dt);
        }
        v.finish=std::max(v.finish,t);
        v.sum+=t;
    };
    add(tx(src)); add(rx(d.dst));
    if(k>=0){add(up(src,k));add(down(d.dst,k));}
    std::sort(touched.begin(),touched.end());
    for(int i:touched){v.others+=flows[i].impact;flows[i].impact=0;}
    touched.clear();
    return v;
}
int path_or_joint(Flow& f) {
    using Score=std::tuple<double,double,int,uint64_t>;
    Score best;
    int best_path=-2;
    int k1=random(f.id,3)%spines;
    int k2=spines==1?0:(k1+1+random(f.id,4)%(spines-1))%spines;
    bool detailed=policy=="social" || policy=="socialcap" || policy=="self" || policy=="repeat";
    int choices=receiver=="joint"?f.options.size():1;
    for(int i=0;i<choices;++i) {
        const Offer& d=f.options.at(i);
        bool local=leaf(f.src)==leaf(d.dst);
        double receive=!detailed && receiver=="joint"?load(rx(d.dst),d.size,policy):0.;
        for(int k=local?-1:0;k<(local?0:spines);++k) {
            if(policy=="p2c" && k>=0 && k!=k1 && k!=k2) continue;
            Burden cost;
            if(detailed) cost=social_cost(f.src,d,k);
            else {
                double a=local || policy=="dst"?0.:load(up(f.src,k),d.size,policy);
                double b=local || policy=="src"?0.:load(down(d.dst,k),d.size,policy);
                if(policy=="ff" && !local &&
                   (!up(f.src,k).ids.empty() || !down(d.dst,k).ids.empty())) continue;
                cost.finish=std::max({a,b,receive});
                cost.sum=a+b+receive;
            }
            Score score{cost.finish+cost.others+d.penalty,cost.sum,i,random(f.id,100+k)};
            if(best_path==-2 || score<best) {
                best=score;
                best_path=k;
                f.estimate=std::llround(cost.finish);
                f.external=std::llround(cost.others);
            }
        }
    }
    if(best_path==-2) {
        check(policy=="ff","no candidate path");
        f.fallback=1;
        return random(f.id,1)%spines;
    }
    f.select(f.options.at(std::get<2>(best)));
    return best_path;
}
int choose(Flow& f) {
    if(receiver=="joint") return path_or_joint(f);
    int best=0;
    Key rack_best{std::numeric_limits<int>::max(),0};
    double min_cost=std::numeric_limits<double>::infinity();
    if(receiver!="first") for(size_t i=0;i<f.options.size();++i) {
        const Offer& d=f.options.at(i);
        // NetKV, a single locality tier, known effective sizes, equal external
        // congestion (zero), common latency. Compute terms supplied by input.
        double score=d.penalty;
        if(receiver=="netkv") score+=load(tx(f.src),d.size,"count");
        else if(receiver=="jsq") score=rx(d.dst).ids.size();
        else if(receiver=="rack") {
            // Equal-QP receiver count first, then total active ingress of its rack.
            int rack=0;
            for(int k=0;k<spines;++k) rack+=down(d.dst,k).ids.size();
            Key q{int(rx(d.dst).ids.size()),rack};
            if(q<rack_best){best=i;rack_best=q;}
            continue;
        }
        else score+=load(rx(d.dst),d.size,"cap");
        if(score<min_cost){best=i;min_cost=score;}
    }
    f.select(f.options[best]);
    if(leaf(f.src)==leaf(f.dst)) return -1;
    if(policy=="fixed") {
        check(f.fixed>=0 && f.fixed<spines,"invalid fixed path");
        return f.fixed;
    }
    if(policy=="ecmp") return -1;
    if(pair_table()) return reserved(f);
    check(cost_policy() || policy=="p2c"
          || policy=="ff" || policy=="src" || policy=="dst","unknown policy");
    if(!best) return path_or_joint(f);
    // Resolve the path for the already selected host, without losing order.
    std::swap(f.options[0],f.options[best]);
    int k=path_or_joint(f);
    std::swap(f.options[0],f.options[best]);
    return k;
}
void admit(int id) {
    auto& f=flows.at(id);
    auto t0=Clock::now();
    decision=now();
    pick_port(f,choose(f));
    f.rx_n=rx(f.dst).ids.size();
    f.tx_n=tx(f.src).ids.size();
    rx(f.dst).add(f); tx(f.src).add(f);
    f.at_tx=tx(f.src).clock; f.at_rx=rx(f.dst).clock;
    if(f.path>=0) {
        auto& a=up(f.src,f.path); auto& b=down(f.dst,f.path);
        f.up_n=a.ids.size(); f.down_n=b.ids.size();
        a.add(f);b.add(f);
        f.at_up=a.clock; f.at_down=b.clock;
    }
    cpu.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t0).count());
    if(latency) Simulator::Schedule(NanoSeconds(latency),&Replay::issue,this,id);
    else issue(id);
}
void release(int id) {
    const auto& f=flows.at(id);
    tx(f.src).remove(f);rx(f.dst).remove(f);
    if(f.path<0) return;
    up(f.src,f.path).remove(f); down(f.dst,f.path).remove(f);
    if(pair_table() && !f.fallback) {
        auto& owner=booked.at(domain(f)).at(f.path);
        check(owner==id,"release by wrong owner");
        owner=-1;
    }
}
