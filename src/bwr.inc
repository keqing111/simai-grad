// Additional comparisons only. No privileged feedback in the primary driver.
// BWRH eq. (1), BWRHF eq. (3) of Noormohammadpour et al., arXiv:1908.09070.
// Enumerate all the equal-hop legal paths of this Clos, including access links.
bool explicit_ack=false;
double ack_left(int i) {
    const auto& f=flows.at(i);
    auto driver=n.Get(f.src)->GetObject<RdmaDriver>();
    auto qp=driver->m_rdma->GetQp(serverAddress[f.dst].Get(),f.port,3);
    if(!qp) {
        check(decision==f.ready,"missing QP during ACK baseline");
        return double(f.size);
    }
    check(qp->sport==f.port && qp->m_size==f.size && qp->snd_una<=f.size,"unexpected QP");
    return double(f.size-qp->snd_una);
}
double bwr_value(int src,const Offer& d,int k) {
    std::map<int,double> old;
    double solo=0., sum=0.;
    auto edge=[&](const Link& e) {
        double own=8.*d.size/e.rate;
        solo=std::max(solo,own);
        sum+=own;
        for(int id:e.ids) {
            double r=8.*remaining_work(id)/e.rate;
            sum+=r;
            old[id]=std::max(old[id],r);
        }
    };
    edge(tx(src)); edge(rx(d.dst));
    if(k>=0){edge(up(src,k));edge(down(d.dst,k));}
    if(policy=="bwrhf") return sum;
    for(const auto& item:old) solo+=item.second;
    return solo;
}
