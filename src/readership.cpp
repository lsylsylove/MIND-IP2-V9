// Past reader profiles for an article, based on the supplied pre-period history.
// Observations age out after six hours. No click labels are passed to this code.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int dim=64;
struct Readers {
    float sum[dim]={};
    int n=0;
    void add(const float *x,int sign) {
        n+=sign;
        for(int k=0;k<dim;++k) sum[k]+=sign*x[k];
        if(n==0) std::fill(sum,sum+dim,0.f);
    }
    void write(const float *x,const float *article,float *out) const {
        float xx=0,xc=0,xa=0;
        for(int k=0;k<dim;++k){
            xx+=sum[k]*sum[k];
            xc+=sum[k]*x[k];
            xa+=sum[k]*article[k];
        }
        float norm=std::sqrt(xx+16.f);
        out[0]=xc*4/norm;
        out[1]=xc*25/(n+30);
        out[2]=xa*4/norm;
        out[3]=xa*25/(n+30);
        out[4]=std::sqrt(std::max(0.f,xx-n))*8/(n+30);
    }
};
struct Item { Readers all,small,bins[4]; };
}

extern "C" void readership(int n,int size,const int *times,const int *order,
                           const int64_t *ptr,const int *ids,const float *profiles,
                           const float *articles,const int *valid,float *output) {
    const int split[3]={5,15,45};
    std::vector<Item> table(size);
    auto change=[&](int r,int sign){
        if(!valid[r]) return;
        int w=ptr[r+1]-ptr[r],b=std::lower_bound(split,split+3,w)-split;
        const float *x=profiles+dim*r;
        for(auto j=ptr[r];j<ptr[r+1];++j) {
            auto &a=table[ids[j]];
            a.all.add(x,sign);
            a.bins[b].add(x,sign);
            if(w<=10) a.small.add(x,sign);
        }
    };
    int low=0;
    for(int start=0,end;start<n;start=end){
        int t=times[order[start]];
        for(end=start+1;end<n && times[order[end]]==t;++end){}
        while(low<start && times[order[low]]<t-21600) change(order[low++],-1);
        for(int i=start;i<end;++i){
            int r=order[i],w=ptr[r+1]-ptr[r],b=std::lower_bound(split,split+3,w)-split;
            const float *x=profiles+dim*r;
            for(auto j=ptr[r];j<ptr[r+1];++j){
                const auto &a=table[ids[j]];
                const float *v=articles+dim*ids[j];
                float *f=output+16*j;
                a.all.write(x,v,f);
                a.bins[b].write(x,v,f+5);
                a.small.write(x,v,f+10);
                float prod=0;
                for(int k=0;k<dim;++k) prod+=x[k]*v[k];
                f[15]=prod*5;
            }
        }
        for(int i=start;i<end;++i) change(order[i],1);
    }
}
