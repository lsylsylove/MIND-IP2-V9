// Estimate how candidate inclusion changes with the depth of similar earlier slates.
// All members of a timestamp group read the same strictly earlier prefix.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int window=8192;
constexpr int stride=65536;
// The containment kernel emphasizes near-subsets, even at dissimilar widths.
struct Weight { float yes,raw; int group; bool recent; };
struct Bin {
    double sum[6]={},early=0,late=0,all=0,now=0;
    void add(int group,bool recent,float score) {
        sum[group]+=score;
        if(group<3) early+=score;
        if(group>=4) late+=score;
        all+=score;
        if(recent) now+=score;
    }
};
}

extern "C" void containment(int n,int articles,const int *time,const int *,
                          const int64_t *p,const int *ids,const int *order,
                          const int *,float *out) {
    std::vector<int> blocks{0};
    while(blocks.back()<n){
        int next=std::min(n,blocks.back()+stride);
        while(next<n && time[order[next]]==time[order[next-1]]) ++next;
        blocks.push_back(next);
    }
    #pragma omp parallel for schedule(dynamic) num_threads(18)
    for(int z=1;z<(int)blocks.size();++z){
        int begin=blocks[z-1],stop=blocks[z],low=std::max(0,begin-window);
        while(low<begin && low>0 && time[order[low]]==time[order[low-1]]) ++low;
        int base=low;
        std::vector<std::vector<int>> index(articles);
        std::vector<int> first(articles),width(stop-base);
        std::vector<uint16_t> matches(stop-base);
        std::vector<Weight> weights(stop-base);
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
                Bin total;
                int query=std::max(1,w-1);
                for(int b=low-base;b<start-base;++b){
                    int m=matches[b];
                    if(!m) continue;
                    int s=width[b];
                    int g=s*3<=w ? 0 : s*4<=3*w ? 1 : s<w ? 2 : s==w ? 3 : 3*s<=4*w ? 4:5;
                    // A matching proportion close to one carries much more weight.
                    float den=1.f/std::min(s,query);
                    float ratio=float(std::min(s,query))/std::max(s,query);
                    auto kernel=[&](int count){
                        float q=std::min(1.f,count*den);
                        float q2=q*q;
                        return q2*q2*q2*(.25f+.75f*ratio);
                    };
                    bool recent=(start-base-b<=512);
                    auto &x=weights[b];
                    x={kernel(m-1),kernel(m),g,recent};
                    total.add(g,recent,x.raw);
                }
                for(auto j=p[r];j<p[r+1];++j){
                    const auto &a=index[ids[j]];
                    Bin included,remove;
                    for(int u=first[ids[j]];u<int(a.size());++u){
                        auto &x=weights[a[u]];
                        included.add(x.group,x.recent,x.yes);
                        remove.add(x.group,x.recent,x.raw);
                    }
                    auto rate=[](double yes,double sum,double exclude,double prior){
                        return float(yes/(yes+std::max(0.,sum-exclude)+prior));
                    };
                    float *f=out+16*j;
                    for(int g=0;g<6;++g)
                        f[g]=5*rate(included.sum[g],total.sum[g],remove.sum[g],.3);
                    f[6]=5*rate(included.early,total.early,remove.early,.75);
                    f[7]=5*rate(included.late,total.late,remove.late,.75);
                    f[8]=5*rate(included.all,total.all,remove.all,.75);
                    f[9]=5*rate(included.now,total.now,remove.now,.1);
                    f[10]=std::log1p(included.all)/3;
                    f[11]=std::log1p(included.now)/2;
                    f[12]=std::log((.05f+f[6])/(.05f+f[7]));
                    f[13]=std::log((.05f+f[3])/(.05f+f[2]));
                    f[14]=std::log((.05f+f[9])/(.05f+f[8]));
                    f[15]=std::log((.05f+f[4])/(.05f+f[3]));
                }
            }
            for(int i=start;i<end;++i) add(i);
        }
    }
}
