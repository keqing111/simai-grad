// Holdout-only admission kernel. Input contains the 48 fixed directed routes,
// 32 idle rack counts and the sizes of the 12 new rings. No simulator state.
#include <algorithm>
#include <array>
#include <cstdint>
#include <ctime>
#include <tuple>

namespace {
constexpr int racks = 32, jobs = 12, old_edges = 48;
struct Port { int up[2]{}, down[2]{}, degree{}; };
struct Route { int peak, sum, spine; };

inline Route choose(const Port& src, const Port& dst, int size) {
    auto price = [&](int k) {
        int x = std::min(src.up[k], size), y = std::min(dst.down[k], size);
        return Route{std::max(x,y), x+y, k};
    };
    Route a = price(0), b = price(1);
    return std::tie(a.peak, a.sum) <= std::tie(b.peak, b.sum) ? a : b;
}

// mode 0 fit_guard, 1 binary_guard, 2 size_guard.
[[gnu::noinline]] int decide(const int* input, int mode, int* decisions) {
    if (mode < 0 || mode > 2) return -1;
    Port ports[racks]{};
    bool available[racks]{};
    const int *slots = input + 4*old_edges, *sizes = slots + racks;
    for (int a = 0; a < racks; ++a) {
        if (slots[a] != 4) return -2;
        available[a] = true;
    }
    for (int i = 0; i < old_edges; ++i) {
        const int* e = input + 4*i;
        int a=e[0], b=e[1], k=e[2], v=e[3];
        if (a<0 || a>=racks || b<0 || b>=racks || a==b || k<0 || k>1 ||
            v<=0 || v>(1<<20) || ports[a].up[k] || ports[b].down[k]) return -3;
        ports[a].degree++;
        ports[a].up[k] = ports[b].down[k] = mode == 1 ? 1 : v;
    }
    std::array<int,jobs> order{};
    for (int i=0; i<jobs; ++i) {
        if (sizes[i]<=0 || sizes[i]>(1<<20)) return -4;
        order[i]=i;
    }
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        return sizes[i] == sizes[j] ? i < j : sizes[i] > sizes[j];
    });
    for (int j : order) {
        int left=-1, right=-1, forward=-1, reverse=-1;
        std::array<int,5> best{};
        for (int a=0; a<racks; ++a) if (available[a]) {
            for (int b=a+1; b<racks; ++b) if (available[b]) {
                int x=ports[a].degree, y=ports[b].degree;
                Route u{}, v{};
                std::array<int,5> key{};
                if (mode == 2) {
                    key = x<=y ? std::array<int,5>{x,a,y,b,0} : std::array<int,5>{y,b,x,a,0};
                } else {
                    u=choose(ports[a],ports[b],sizes[j]);
                    v=choose(ports[b],ports[a],sizes[j]);
                    key={std::max(0,x-1)+std::max(0,y-1),std::max(u.peak,v.peak),u.sum+v.sum,a,b};
                }
                if (left<0 || key<best) {
                    left=a; right=b; best=key; forward=u.spine; reverse=v.spine;
                }
            }
        }
        if (left<0) return -5;
        if (mode==2) {
            forward=choose(ports[left],ports[right],sizes[j]).spine;
            reverse=choose(ports[right],ports[left],sizes[j]).spine;
        }
        available[left]=available[right]=false;
        *decisions++=j+16; *decisions++=left; *decisions++=right;
        *decisions++=forward; *decisions++=reverse;
    }
    return 0;
}
}

extern "C" int placement(const int* input, int mode, int* result, int repeats,
                         std::int64_t* cpu_ns) {
    if (!input || !result || !cpu_ns || repeats<=0) return -6;
    timespec start{}, end{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &start)) return -7;
    for (int i=0; i<repeats; ++i) {
        int status=decide(input,mode,result);
        if (status) return status;
        asm volatile("" : : "r"(result) : "memory");
    }
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &end)) return -7;
    *cpu_ns=(end.tv_sec-start.tv_sec)*1000000000LL+end.tv_nsec-start.tv_nsec;
    return 0;
}
