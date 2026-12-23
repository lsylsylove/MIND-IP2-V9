// Compare a slate to recent slates using only the OTHER candidates as a query.
// All members of a timestamp group read the same strictly earlier prefix.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int window=4096;
constexpr int stride=65536;
struct Weights { float normal,strong; int group; };
struct Sums {
    float total=0, high=0,by[4]={},best=0;
    void add(const Weights &x){
        total+=x.normal;
        high+=x.strong;
        by[x.group]+=x.normal;
        best=std::max(best,x.normal);
    }
};
}

extern "C" void neighbors(int n,int articles,const int *time,const int *,
                          const int64_t *p,const int *ids,const int *order,
                          const int *,float *out) {
    std::vector<int> blocks{0};
    while(blocks.back()<n){
        int next=std::min(n,blocks.back()+stride);
        while(next<n && time[order[next]]==time[order[next-1]]) ++next;
        blocks.push_back(next);
    }
    #pragma omp parallel for schedule(dynamic) num_threads(14)
    for(int z=1;z<(int)blocks.size();++z){
        int begin=blocks[z-1],stop=blocks[z],low=std::max(0,begin-window);
        while(low<begin && low>0 && time[order[low]]==time[order[low-1]]) ++low;
        int base=low;
        std::vector<std::vector<int>> index(articles);
        std::vector<int> first(articles),width(stop-base);
        std::vector<uint16_t> matches(stop-base);
        std::vector<Weights> weights(stop-base);
        auto add=[&](int i){
            int r=order[i];
            width[i-base]=p[r+1]-p[r];
            for(auto j=p[r];j<p[r+1];++j) index[ids[j]].push_back(i-base);
        };
        for(int i=low;i<begin;++i) add(i);
        for(int start=begin,end;start<stop;start=end){
            int t=time[order[start]];
            for(end=start+1;end<stop && time[order[end]]==t;++end){}
            while(start-low>window){
                int old=time[order[low]];
                do {++low;} while(low<start && time[order[low]]==old);
            }
            for(int i=start;i<end;++i){
                int r=order[i],w=p[r+1]-p[r];
                std::fill(matches.begin()+low-base,matches.begin()+start-base,0);
                for(auto j=p[r];j<p[r+1];++j){
                    const auto &a=index[ids[j]];
                    int &k=first[ids[j]];
                    while(k<int(a.size()) && a[k]<low-base) ++k;
                    for(int b=k;b<int(a.size());++b) ++matches[a[b]];
                }
                Sums full;
                for(int b=low-base;b<start-base;++b){
                    if(!matches[b]) continue;
                    int s=width[b],m=matches[b];
                    int g=(s*2<w ? 0 : s<w ? 1 : s<=w+w/2 ? 2:3);
                    float den=1.f/(std::max(1,w-1)*s);
                    float sim=float(m*m)*den;
                    full.add({sim,sim*sim*sim,g});
                    sim=float((m-1)*(m-1))*den;
                    weights[b]={sim,sim*sim*sim,g};
                }
                for(auto j=p[r];j<p[r+1];++j){
                    const auto &a=index[ids[j]];
                    Sums found,excluded;
                    int k=first[ids[j]];
                    for(int u=k;u<int(a.size());++u){
                        int b=a[u];
                        auto &x=weights[b];
                        found.add(x);
                        int m=matches[b];
                        float sim=float(m*m)/(std::max(1,w-1)*width[b]);
                        excluded.add({sim,sim*sim*sim,x.group});
                    }
                    auto rate=[](float yes,float all,float remove,float prior){
                        return yes/(yes+std::max(0.f,all-remove)+prior);
                    };
                    float *f=out+16*j;
                    f[0]=std::log1p(found.total)/4;
                    f[1]=std::log1p(found.high)/3;
                    f[2]=rate(found.total,full.total,excluded.total,2)*5;
                    f[3]=rate(found.high,full.high,excluded.high,.1f)*5;
                    f[4]=found.best*3;
                    f[5]=std::log1p(float(a.size()-k))/5;
                    for(int g=0;g<4;++g){
                        f[6+g]=rate(found.by[g],full.by[g],excluded.by[g],1)*5;
                        f[10+g]=std::log1p(found.by[g])/3;
                    }
                    f[14]=std::log((.05f+f[6]+f[7])/(.05f+f[8]+f[9]));
                    f[15]=std::log((.02f+f[3])/(.02f+f[2]));
                }
            }
            for(int i=start;i<end;++i) add(i);
        }
    }
}
