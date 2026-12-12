// Timed collective / KV traffic source for SimAI's AstraSimNetwork.cc.
// Data plane: original sim_send -> SendFlow -> RDMA -> qp_finish.
// Workload completion and release decisions happen only on QpComplete.
#pragma once
#include <memory>
#include <iomanip>
#include <random>
#include <set>
#include <stdexcept>
#include <chrono>
#include <limits>
#include <tuple>
#include <cstdint>
#include <numeric>

namespace lab {
using Ns = int64_t;
using Bytes = uint64_t;
using Key = std::pair<int,int>;
using Clock = std::chrono::steady_clock;
static Ns now() {return Simulator::Now().GetNanoSeconds();}
static void check(bool ok, const std::string& what) {
    if(!ok) throw std::runtime_error(what);
}
struct Flow {
    Ns start, gap, ready=-1, finish=-1, launch=-1;
    int src,dst,fixed,job,step,id;
    Bytes size;
    int path=-1, port=0, observed=-1, fallback=0;
    uint64_t packets=0;
};
struct Step { std::vector<int> ids; int left=0; };
struct Replay {
    int leaves, per_leaf, spines, hosts;
    uint64_t seed;
    bool audit;
    std::string policy;
    std::vector<Flow> flows;
    std::vector<std::unique_ptr<ASTRASimNetwork>> network;
    std::map<Key,Step> stages;
    std::map<Key,std::vector<int>> booked;
    std::set<std::tuple<int,int,int>> ports;
    int remaining=0;
    std::ofstream out;
    int leaf(int h) const {return h/per_leaf;}
    // Stable independent randomness for each flow, regardless of event ordering.
    static uint64_t mix(uint64_t x) {
        x+=0x9e3779b97f4a7c15ULL;
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x=(x^(x>>27))*0x94d049bb133111ebULL;
        return x^(x>>31);
    }
    uint64_t random(int id, int draw=0) const {
        return mix(seed ^ mix(((uint64_t)id<<32) | (uint32_t)draw));
    }
    // The actual ECMP next-hop table can be in any order. Map its *node id*
    // back to a physical spine. This is essential for comparing two leaves.
    int route(int src,int dst,int port) const {
        if(leaf(src)==leaf(dst)) return -1;
        int sw = hosts+leaf(src);
        const auto& v=nextHop.at(n.Get(sw)).at(n.Get(dst));
        check(v.size()==(size_t)spines,"unexpected next hop count");
        uint32_t buf[3]={serverAddress[src].Get(),serverAddress[dst].Get(),
                         (uint32_t)port | ((uint32_t)100<<16)};
        size_t i=HostEcmpHash(reinterpret_cast<uint8_t*>(buf),12,sw)%v.size();
        int path=(int)v.at(i)->GetId()-hosts-leaves;
        check(path>=0 && path<spines,"not a spine");
        return path;
    }
    void pick_port(Flow& f, int target) {
        const int base=1024, count=65536-base;
        int offset=random(f.id)%count;
        for(int d=0;d<count;++d) {
            int p=base+(offset+d)%count;
            if(ports.count({f.src,f.dst,p})) continue;
            int path=route(f.src,f.dst,p);
            if(target<0 || target==path) {
                f.port=p; f.path=path;
                ports.emplace(f.src,f.dst,p);
                return;
            }
        }
        throw std::runtime_error("source port pool exhausted");
    }
    Key domain(const Flow& f) const {
        return policy=="ark_global"?Key{0,0}:Key{leaf(f.src),leaf(f.dst)};
    }
    int choose(Flow& f) {
        if(leaf(f.src)==leaf(f.dst)) return -1;
        if(policy=="fixed") {
            check(f.fixed>=0 && f.fixed<spines,"invalid fixed path");
            return f.fixed;
        }
        if(policy=="ecmp") return -1;
        if(policy=="ark" || policy=="ark_global") {
            auto& table=booked[domain(f)];
            if(table.empty()) table.assign(spines,-1);
            for(int k=0;k<spines;++k) if(table[k]<0) {
                table[k]=f.id;
                return k;
            }
            f.fallback=1;
            return random(f.id,1)%spines;
        }
        throw std::runtime_error("unknown policy");
    }
    static void sent(void* opaque) {
        delete static_cast<AstraSim::SendPacketEventHandlerData*>(opaque);
    }
    void start(int id) {
        auto& f=flows.at(id);
        check(f.ready<0,"duplicate release");
        f.ready=now();
        pick_port(f,choose(f));
        issue(id);
    }
    void issue(int id) {
        auto& f=flows.at(id);
        portNumber.at(f.src).at(f.dst)=f.port;
        AstraSim::sim_request req{};
        req.srcRank=f.src; req.dstRank=f.dst; req.tag=id; req.reqCount=f.size;
        req.flowTag=AstraSim::ncclFlowTag(0,0,id,-1,f.src,f.dst,f.size,nullptr,id,false);
        auto* event=new AstraSim::SendPacketEventHandlerData(
              static_cast<AstraSim::Sys*>(nullptr),f.src,f.dst,id);
        network.at(f.src)->sim_send(nullptr,f.size,0,f.dst,id,&req,sent,event);
    }
    void finish(int src,int dst,Bytes size,int id,int port,Ns launched) {
        auto& f=flows.at(id);
        check(f.finish<0 && f.src==src && f.dst==dst && f.size==size && f.port==port,
              "invalid completion");
        f.finish=now(); f.launch=launched;
        if(audit && f.path>=0) check(f.observed==f.path && f.packets>0,"wrong spine");
        if((policy=="ark" || policy=="ark_global") && f.path>=0 && !f.fallback) {
            auto& owner=booked.at(domain(f)).at(f.path);
            check(owner==id,"release by wrong owner");
            owner=-1;
        }
        out<<id<<','<<f.src<<','<<f.dst<<','<<size<<','<<f.ready<<','<<f.launch<<','
           <<f.finish<<','<<f.path<<','<<f.observed<<','<<f.port<<','<<f.packets
           <<','<<f.fallback<<','<<f.job<<','<<f.step<<'\n';
        if(f.job>=0 && --stages.at({f.job,f.step}).left==0) {
            auto next=stages.find({f.job,f.step+1});
            if(next!=stages.end()) for(int j: next->second.ids) {
                const auto& g=flows.at(j);
                Simulator::Schedule(NanoSeconds(std::max(g.start-now(),g.gap)),&Replay::start,this,j);
            }
        }
        if(--remaining==0) Simulator::Stop();
    }
    static void inspect(Replay* self, int spine, Ptr<const Packet> p, uint32_t q) {
        CustomHeader ch(CustomHeader::L2_Header|CustomHeader::L3_Header|CustomHeader::L4_Header);
        ch.getInt=0; p->PeekHeader(ch);
        if(ch.l3Prot!=0x11) return;
        int src=(ch.sip>>8)&0xffff, dst=(ch.dip>>8)&0xffff;
        auto it=sender_src_port_map.find({ch.udp.sport,{src,dst}});
        check(it!=sender_src_port_map.end(),"unidentified UDP packet");
        auto& f=self->flows.at(it->second.tag_id);
        check(f.path==spine,"observed port maps to a different spine");
        f.observed=spine;
        f.packets++;
    }
    void run(int argc,char** argv) {
        check(argc>=7,"usage: SimAIReplay POLICY LEAVES PER_LEAF SPINES SEED AUDIT");
        policy=argv[1];leaves=std::stoi(argv[2]);per_leaf=std::stoi(argv[3]);spines=std::stoi(argv[4]);
        hosts=leaves*per_leaf;
        seed=std::stoull(argv[5]);audit=std::stoi(argv[6])!=0;
        check(std::ifstream("topo.txt").good() && std::ifstream("SimAI.conf").good(),"missing input");
        std::ifstream input("traffic.txt");
        Flow f{};
        while(input>>f.start>>f.src>>f.dst>>f.size>>f.fixed>>f.job>>f.step>>f.gap) {
            f.id=flows.size();
            check(f.src>=0 && f.dst>=0 && f.src<hosts && f.dst<hosts && f.src!=f.dst &&
                  f.size>0 && f.start>=0 && f.gap>=0 && f.step>=0,"bad traffic row");
            flows.push_back(f);
            if(f.job>=0) {
                auto& stage=stages[{f.job,f.step}];
                stage.ids.push_back(f.id);
                stage.left++;
            }
        }
        check(input.eof() && !flows.empty(),"malformed or empty traffic");
        for(const auto& st: stages)
            check(st.first.second==0 || stages.count({st.first.first,st.first.second-1}),"missing predecessor");
        remaining=flows.size();
        RngSeedManager::SetSeed(1);
        RngSeedManager::SetRun(seed+1);
        std::srand(seed);
// MTP defaults to ByExecutionTime even when given one worker.
        // Use ns-3's sequential implementation and parallelize separate trials.
        GlobalValue::Bind("SimulatorImplementationType",StringValue("ns3::DefaultSimulatorImpl"));
        check(main1("./topo.txt","./SimAI.conf")==0,"setup failed");
        check(Time::GetResolution()==Time::NS,"expected nanosecond timebase");
        check(node_num==static_cast<uint32_t>(hosts+leaves+spines) && nvswitch_num==0,
              "topology mismatch");
        for(int i=0;i<hosts;++i) network.emplace_back(new ASTRASimNetwork(i,0));
        if(audit) for(int l=0;l<leaves;++l) for(int s=0;s<spines;++s) {
            auto sw=n.Get(hosts+l);
            auto idx=nbr2if.at(sw).at(n.Get(hosts+leaves+s)).idx;
            bool ok=sw->GetDevice(idx)->TraceConnectWithoutContext("QbbDequeue",
                       MakeBoundCallback(&Replay::inspect,this,s));
            check(ok,"cannot attach packet observer");
        }
        out.open("flows.csv");
        out<<"id,src,dst,bytes,ready_ns,launch_ns,finish_ns,path,observed,port,packets,fallback,job,step\n";
        for(const auto& x:flows) if(!x.step)
            Simulator::Schedule(NanoSeconds(x.start),&Replay::start,this,x.id);
        Simulator::Run();
        out.close();
        check(!remaining && sentHash.empty() && sender_src_port_map.empty() &&
              waiting_to_sent_callback.empty() && waiting_to_notify_receiver.empty() &&
              sent_chunksize.empty() && received_chunksize.empty(), "incomplete replay");
        std::cout<<"completed="<<flows.size()<<" end_ns="<<now()<<std::endl;
        Simulator::Destroy();
    }
};
static Replay active;
} // namespace lab

void replay_done(int src,int dst,uint64_t bytes,int id,uint16_t port,int64_t launched) {
    lab::active.finish(src,dst,bytes,id,port,launched);
}
int replay_main(int argc, char** argv) {
    try {lab::active.run(argc,argv);return 0;}
    catch(const std::exception& e){std::cerr<<"replay: "<<e.what()<<std::endl;return 2;}
}
