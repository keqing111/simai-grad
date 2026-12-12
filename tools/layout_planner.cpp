// Reproduce the fixed fast-path AllReduce decisions. This program generates
// rank tables only. Network timings always come from the SimAI QP replays.
#include <algorithm>
#include <array>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
constexpr int MAX_L=128, MAX_W=8, HEALTHY=4, REPEATS=32, BLOCKS=9;
using Row=std::array<int,MAX_L>;
using Plan=std::array<Row,MAX_W>;
using Score=std::pair<int,int>;
enum Mode{SHARED, FULL, MASK};
struct Input { int l,w; Row label,priority; };

int paths(int x,int y){
    return 15 & ~(1<<x) & ~(1<<y);  // shifting by 4 leaves all four bits unchanged
}
bool mixed(int x,int y){
    return x!=HEALTHY && y!=HEALTHY && x!=y;
}
Score conflicts(const Input& a,const Row& row){
    Score s{};
    for(int h=1;h<a.l;h*=2){
        int n=0;
        for(int i=0;i<a.l;i+=2*h)
            for(int j=i;j<i+h;++j)
                n+=mixed(a.label[row[j]],a.label[row[j+h]]);
        s.first=2*s.first+(n!=0);
        s.second=2*s.second+n;
    }
    return s;
}

Row nearest(const Input& a){
    Row r;
    r.fill(-1);
    r[0]=0;
    std::array<bool,MAX_L> occupied{};
    occupied[0]=true;
    int ref=0;
    for(int step=1;step<a.l;++step){
        int h=1;
        while(h<a.l && r[ref^h]>=0) h*=2;
        if(h==a.l) throw std::logic_error("nearest cannot extend");
        int winner=-1,high=-1;
        for(int p=0;p<a.l-1;++p){
            int leaf=a.priority[p];
            if(occupied[leaf]) continue;
            // Same slow rate on all affected links. More healthy paths
            // means greater aggregate capacity. Preserve the priority order.
            int n=__builtin_popcount(paths(a.label[r[ref]],a.label[leaf]));
            if(n>high){winner=leaf; high=n;}
        }
        r[ref^h]=winner;
        occupied[winner]=true;
        if(step%2==0) ref^=h;
    }
    return r;
}

Row shared(const Input& a){
    std::array<Row,5> bins{};
    std::array<int,5> count{};
    Row best{};
    for(int i=0;i<a.l;++i){
        best[i]=i;
        int c=a.label[i];
        bins[c][count[c]++]=i;
    }
    Score score=conflicts(a,best);
    auto consider=[&](const Row& candidate){
        Score s=conflicts(a,candidate);
        if(s<score){score=s;best=candidate;}
    };
    Row sorted{};
    int pos=0;
    for(int c=4;c>=0;--c)
        for(int i=0;i<count[c];++i) sorted[pos++]=bins[c][i];
    consider(sorted);
    int width=a.l;
    for(;;width/=2){
        int needed=0;
        for(int c=0;c<4;++c) needed+=(width-count[c]%width)%width;
        if(needed<=count[4]) break;
    }
    Row padded{};
    int clean=0;
    pos=0;
    for(int c=3;c>=0;--c){
        for(int i=0;i<count[c];++i) padded[pos++]=bins[c][i];
        while(pos%width) padded[pos++]=bins[4][clean++];
    }
    while(pos<a.l) padded[pos++]=bins[4][clean++];
    consider(padded);
    consider(nearest(a));
    Row parity{};
    std::array<int,2> next{0,a.l/2};
    Row ascending{};
    pos=0;
    for(int c=0;c<=4;++c)
        for(int i=0;i<count[c];++i) ascending[pos++]=bins[c][i];
    for(int k=0;k<a.l;++k) parity[k]=ascending[next[__builtin_parity(k)]++];
    consider(parity);
    return best;
}

Plan rotate(const Input& a,const Row& base){
    std::array<Row,5> bins{};
    std::array<int,5> count{};
    for(int i=0;i<a.l;++i){
        int c=a.label[base[i]];
        bins[c][count[c]++]=i;
    }
    Plan rotated{};
    rotated[0]=base;
    for(int c=0;c<=4;++c){
        int m=count[c];
        for(int j=1;j<a.w;++j){
            int k=j*m/a.w;
            for(int i=0;i<m;++i){
                rotated[j][bins[c][i]]=base[bins[c][k]];
                if(++k==m) k=0;
            }
        }
    }
    return rotated;
}

// Exact comparison with 12 units per message. Reverse traffic is symmetric.
int cost(const Input& a,const Plan& rows){
    int total=0;
    for(int h=1;h<a.l;h*=2){
        std::array<std::array<int,4>,MAX_L> load{};
        int peak=0;
        for(int j=0;j<a.w;++j){
            const Row& order=rows[j];
            for(int i=0;i<a.l;++i){
                int x=order[i],y=order[i^h];
                int mask=paths(a.label[x],a.label[y]);
                int units=12/__builtin_popcount(mask);
                for(int p=0;p<4;++p)
                    if(mask&(1<<p)) peak=std::max(peak,load[x][p]+=units);
            }
        }
        total=total*2+peak;
    }
    return total;
}

// Test equality to the shared peak, using the physical rack as row key.
// No mixed pair implies a fixed peak under class-preserving permutations.
// Otherwise, the peak falls iff no rack sends half of every lane over one port.
bool improves(const Input& a,const Plan& rows){
    for(int h=1;h<a.l;h*=2){
        Row intersection{};
        for(int j=0;j<a.w;++j){
            const Row& order=rows[j];
            bool any=false;
            for(int i=0;i<a.l;++i){
                int x=order[i];
                if(j && !intersection[x]) continue;
                int c=a.label[x],d=a.label[order[i^h]];
                int candidates=mixed(c,d)?paths(c,d):0;
                intersection[x]=j?(intersection[x]&candidates):candidates;
                any |= (intersection[x]!=0);
            }
            if(!any){
                if(j==0) break;
                return true;
            }
        }
    }
    return false;
}

[[gnu::noinline]] Plan plan(const Input& a,Mode mode){
    const Row base=shared(a);
    Plan original{};
    for(int i=0;i<a.w;++i) original[i]=base;
    if(mode==SHARED) return original;
    Plan shifted=rotate(a,base);
    const bool use=mode==FULL ? cost(a,shifted)<cost(a,original) : improves(a,shifted);
    return use?shifted:original;
}

int64_t cpu_ns(){
    timespec t{};
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)!=0) throw std::runtime_error("no thread CPU clock");
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
void bench(const Input& a){
    int64_t elapsed[3][BLOCKS]{};
    for(int b=0;b<BLOCKS;++b){
        for(int r=0;r<3;++r){
            Mode m=Mode((b+r)%3);
            const auto begin=cpu_ns();
            for(int k=0;k<REPEATS;++k){
                auto output=plan(a,m);
                // A compiler barrier makes every returned table observable.
                asm volatile("" : : "m"(output) : "memory");
            }
            elapsed[m][b]=cpu_ns()-begin;
        }
    }
    for(const auto& mode:elapsed) for(auto t:mode) std::cout << ' ' << t;
}
}

int main(int argc,char** argv){
    const bool timings=argc==2 && std::string(argv[1])=="--time";
    if(argc>1 && !timings) return 2;
    Input a{};
    while(std::cin>>a.l){
        if(!(std::cin>>a.w) || a.l<2 || a.l>MAX_L || (a.l&(a.l-1)) || (a.w!=4 && a.w!=8)) return 2;
        for(int i=0;i<a.l;++i)
            if(!(std::cin>>a.label[i]) || a.label[i]<0 || a.label[i]>4) return 2;
        std::array<bool,MAX_L> seen{};
        for(int i=0;i<a.l-1;++i){
            int k;
            if(!(std::cin>>k) || k<=0 || k>=a.l || seen[k]) return 2;
            seen[k]=true;
            a.priority[i]=k;
        }
        // Warm up all three modes before timing.
        auto b=plan(a,SHARED),f=plan(a,FULL),m=plan(a,MASK);
        if(f!=m || m[0]!=b[0]) return 3;
        std::cout << a.l << ' ' << a.w;
        for(int j=0;j<a.w;++j)
            for(int k=0;k<a.l;++k) std::cout << ' ' << m[j][k];
        if(timings) bench(a);
        std::cout << '\n';
    }
    return std::cin.eof()?0:2;
}
