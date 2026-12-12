// Timed collective / KV traffic source for SimAI's AstraSimNetwork.cc.
// Data plane: original sim_send -> SendFlow -> RDMA -> qp_finish.
// Workload completion and release decisions happen only on QpComplete.
#pragma once
#include <memory>
#include <iomanip>
#include <random>
#include <set>
#include <unordered_set>
#include <sstream>
#include <cmath>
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
static void check(bool ok, const char* what) {
    if(!ok) throw std::runtime_error(what);
}
struct Offer { int dst; Bytes size; Ns penalty; };
struct Flow {
    Ns start, gap, ready=-1, finish=-1, launch=-1;
    int src,dst,fixed,job,step,id;
    Bytes size;
    int path=-1, port=0, observed=-1, fallback=0;
    uint64_t packets=0;
    std::vector<Offer> options;
    Ns penalty=0,estimate=-1,external=-1;
    double at_tx=0,at_rx=0,at_up=0,at_down=0;
    double work_left=0,impact=0;
    Ns sample=-1;
    int up_n=0,down_n=0,rx_n=0,tx_n=0;
    void select(const Offer& x) {dst=x.dst; size=x.size; penalty=x.penalty;}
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
    std::unordered_set<uint64_t> ports;
    std::vector<int16_t> spine_ids;
    void snapshot_routes() {
        // Topology is static within a trial. Snapshot the ECMP bucket order
        // once, not the result of hashing any particular future flow.
        spine_ids.assign(size_t(leaves)*hosts*spines,-1);
        for(int a=0;a<leaves;++a) {
            const auto& table=nextHop.at(n.Get(hosts+a));
            for(int d=0;d<hosts;++d) if(leaf(d)!=a) {
                const auto& v=table.at(n.Get(d));
                check(v.size()==(size_t)spines,"unexpected next hop count");
                for(int i=0;i<spines;++i) {
                    int k=(int)v[i]->GetId()-hosts-leaves;
                    check(k>=0 && k<spines,"not a spine");
                    spine_ids[(size_t(a)*hosts+d)*spines+i]=k;
                }
            }
        }
    }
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
        uint32_t buf[3]={serverAddress[src].Get(),serverAddress[dst].Get(),
                         (uint32_t)port | ((uint32_t)100<<16)};
        size_t i=HostEcmpHash(reinterpret_cast<uint8_t*>(buf),12,sw)%spines;
        return spine_ids[(size_t(leaf(src))*hosts+dst)*spines+i];
    }
    void pick_port(Flow& f, int target) {
        const int base=1024, count=65536-base;
        int offset=random(f.id)%count;
        for(int d=0;d<count;++d) {
            int p=base+(offset+d)%count;
            uint64_t key=(uint64_t(f.src)<<32) | (uint64_t(f.dst)<<16) | uint64_t(p);
            if(ports.count(key)) continue;
            int path=route(f.src,f.dst,p);
            if(target<0 || target==path) {
                f.port=p; f.path=path;
                ports.emplace(key);
                return;
            }
        }
        throw std::runtime_error("source port pool exhausted");
    }
    #include "routing.h"
    static void sent(void* opaque) {
        delete static_cast<AstraSim::SendPacketEventHandlerData*>(opaque);
    }
    void start(int id) {
        auto& f=flows.at(id);
        check(f.ready<0,"duplicate release");
        f.ready=now();
        Ns delay=std::max(now(),next_free)-now()+service;
        next_free=now()+delay;
        if(delay) Simulator::Schedule(NanoSeconds(delay),&Replay::admit,this,id);
        else admit(id);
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
        if(lag) Simulator::Schedule(NanoSeconds(lag),&Replay::release,this,id);
        else release(id);
        out<<id<<','<<f.src<<','<<f.dst<<','<<size<<','<<f.ready<<','<<f.launch<<','
           <<f.finish<<','<<f.path<<','<<f.observed<<','<<f.port<<','<<f.packets
           <<','<<f.fallback<<','<<f.job<<','<<f.step<<','<<f.up_n<<','<<f.down_n<<','
           <<f.rx_n<<','<<f.tx_n<<','<<f.penalty<<','<<f.estimate<<','<<f.external<<'\n';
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
        init_policy(argc,argv);
        std::string line;
        while(std::getline(input,line)) {
            Flow f{};
            std::istringstream row(line);
            check(bool(row>>f.start>>f.src>>f.dst>>f.size>>f.fixed>>f.job>>f.step>>f.gap),
                  "short traffic record");
            Offer opt{};
            while(row>>opt.dst) {
                check(bool(row>>opt.size>>opt.penalty) && opt.penalty>=0 && opt.size>0 &&
                      opt.dst>=0 && opt.dst<hosts && opt.dst!=f.src, "bad decoder");
                f.options.push_back(opt);
            }
            check(row.eof(),"trailing data");
            if(f.options.empty()) f.options.push_back({f.dst,f.size,0});
            check(f.dst==f.options.front().dst && f.size==f.options.front().size,"bad first choice");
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
        snapshot_routes();
        ports.reserve(4096);
        for(int i=0;i<hosts;++i) network.emplace_back(new ASTRASimNetwork(i,0));
        if(audit) for(int l=0;l<leaves;++l) for(int s=0;s<spines;++s) {
            auto sw=n.Get(hosts+l);
            auto idx=nbr2if.at(sw).at(n.Get(hosts+leaves+s)).idx;
            bool ok=sw->GetDevice(idx)->TraceConnectWithoutContext("QbbDequeue",
                       MakeBoundCallback(&Replay::inspect,this,s));
            check(ok,"cannot attach packet observer");
        }
        out.open("flows.csv");
        out<<"id,src,dst,bytes,ready_ns,launch_ns,finish_ns,path,observed,port,packets,fallback,job,step,up_n,down_n,rx_n,tx_n,penalty_ns,estimate_ns,external_ns\n";
        for(const auto& x:flows) if(!x.step)
            Simulator::Schedule(NanoSeconds(x.start),&Replay::start,this,x.id);
        Simulator::Run();
        out.close();
        std::ofstream clockout("schedule_ns.txt");
        for(auto t:cpu) clockout<<t<<'\n';
        if(!lag) {
            for(const auto& a:links) check(a.ids.empty() && !a.bytes,"active flow left");
        }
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
