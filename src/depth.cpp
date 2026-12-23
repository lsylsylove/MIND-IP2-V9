// Article exposure by list length in two trailing windows of traffic.
// The unit of the window is an impression, even if that impression has 300 items.
// Evict whole timestamp groups to keep the result invariant to input order.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int B=13;
constexpr int limits[B-1]={2,3,4,5,6,7,8,9,10,12,17,27};
struct Counts {
    int count[B]={};
    int n=0;
    void add(int bucket,int sign) {
        count[bucket]+=sign;
        n+=sign;
    }
};
}
extern "C" void depth(int n,int articles,const int *times,const int *,
                      const int64_t *ptr,const int *cand,const int *order,
                      const int *,float *out) {
    std::vector<int> group(n);
    for(int i=0;i<n;++i)
        group[i]=std::lower_bound(limits,limits+B-1,ptr[i+1]-ptr[i])-limits;
    for(int scale=0;scale<2;++scale) {
        const int window=scale==0 ? 4000 : 30000;
        std::vector<Counts> items(articles);
        Counts total;
        auto update=[&](int r,int sign) {
            total.add(group[r],sign*int(ptr[r+1]-ptr[r]));
            for(auto j=ptr[r];j<ptr[r+1];++j)
                items[cand[j]].add(group[r],sign);
        };
        int low=0;
        for(int start=0,end;start<n;start=end) {
            const int t=times[order[start]];
            for(end=start+1;end<n && times[order[end]]==t;++end) {}
            while(start-low>window) {
                const int old=times[order[low]];
                do { update(order[low++],-1); } while(low<start && times[order[low]]==old);
            }
            float prior[B], prior_prefix[B], sum=0;
            for(int k=0;k<B;++k) {
                prior[k]=(total.count[k]+1.f)/(total.n+float(B));
                sum+=prior[k];
                prior_prefix[k]=sum;
            }
            for(int i=start;i<end;++i) {
                int row=order[i], g=group[row];
                for(auto j=ptr[row];j<ptr[row+1];++j) {
                    const auto &a=items[cand[j]];
                    float *f=out+32*j+16*scale;
                    int prefix=0;
                    for(int k=0;k<B;++k) {
                        // Smooth rare counts towards the current traffic distribution.
                        float base=1.f+prior[k]*30;
                        f[k]=std::log((a.count[k]+base)/(a.n*prior[k]+base));
                        if(k<=g) prefix+=a.count[k];
                    }
                    f[13]=f[g];
                    f[14]=std::log((prefix+3.f)/(a.n*prior_prefix[g]+3.f));
                    f[15]=std::log1p(float(a.n))/6;
                }
            }
            for(int i=start;i<end;++i) update(order[i],1);
        }
    }
}
