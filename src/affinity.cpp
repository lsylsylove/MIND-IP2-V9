// Summarize earlier readers' public history similarities, never their labels.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Audience {
    int n=0;
    double sums[4]={};
    void add(const float *v,int sign){
        n+=sign;
        for(int k=0;k<4;++k) sums[k]+=v[k]*sign;
    }
};
struct Item {
    Audience all,by_width[5],small;
};
}

extern "C" void affinity(int n,int articles,const int *t,const int *order,
                         const int64_t *ptr,const int *cand,const float *values,float *output){
    std::vector<Item> stats(articles);
    const int limits[4]={2,5,15,40};
    auto bucket=[&](int w){return std::lower_bound(limits,limits+4,w)-limits;};
    auto change=[&](int r,int sign){
        int w=ptr[r+1]-ptr[r],b=bucket(w);
        for(auto j=ptr[r];j<ptr[r+1];++j){
            Item &a=stats[cand[j]];
            a.all.add(values+4*j,sign);
            a.by_width[b].add(values+4*j,sign);
            if(w<=10) a.small.add(values+4*j,sign);
        }
    };
    int low=0;
    for(int start=0,end;start<n;start=end){
        int time=t[order[start]];
        for(end=start+1;end<n && t[order[end]]==time;++end){}
        while(low<start && t[order[low]]<time-86400) change(order[low++],-1);
        for(int i=start;i<end;++i){
            int r=order[i],b=bucket(ptr[r+1]-ptr[r]);
            for(auto j=ptr[r];j<ptr[r+1];++j){
                const Item &a=stats[cand[j]];
                float *f=output+16*j;
                for(int k=0;k<4;++k){
                    f[k]=values[4*j+k];
                    f[k+4]=3*a.all.sums[k]/(a.all.n+50);
                    f[k+8]=3*a.by_width[b].sums[k]/(a.by_width[b].n+25);
                    f[k+12]=3*a.small.sums[k]/(a.small.n+25);
                }
            }
        }
        for(int i=start;i<end;++i) change(order[i],1);
    }
}
