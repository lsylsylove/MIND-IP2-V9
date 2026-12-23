// Estimate candidate visibility near this list length, including local width spikes.
// Both traffic windows count only complete earlier timestamp groups.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int limit=320;
struct Counts {
    int bin[limit+1]={},total=0;
    void add(int w,int sign) { bin[w]+=sign; total+=sign; }
    int count(int a,int b) const {
        int result=0;
        for(int i=std::max(1,a);i<=std::min(b,limit);++i) result+=bin[i];
        return result;
    }
};
}
extern "C" void visibility(int n,int articles,const int *time,const int *,
                           const int64_t *ptr,const int *ids,const int *order,
                           const int *,float *out) {
    for(int scale=0;scale<2;++scale){
        int window=scale?48000:4000;
        std::vector<Counts> item(articles);
        Counts global;
        auto change=[&](int r,int sign){
            int w=std::min<int>(limit,ptr[r+1]-ptr[r]);
            global.add(w,w*sign);
            for(auto j=ptr[r];j<ptr[r+1];++j) item[ids[j]].add(w,sign);
        };
        int low=0;
        for(int start=0,end;start<n;start=end){
            int t=time[order[start]];
            for(end=start+1;end<n && time[order[end]]==t;++end){}
            while(start-low>window) {
                int old=time[order[low]];
                do {change(order[low++],-1);} while(low<start && time[order[low]]==old);
            }
            for(int i=start;i<end;++i){
                int row=order[i],w=std::min<int>(limit,ptr[row+1]-ptr[row]);
                int radius=std::max(2,w/6);
                int lo[]={1,w-radius,w,w+1,w+radius+1,1};
                int hi[]={w-radius-1,w-1,w,w+radius,limit,std::max(1,w/2)};
                float rate[6];
                for(int k=0;k<6;++k)
                    rate[k]=global.count(lo[k],hi[k])/float(std::max(1,global.total));
                for(auto j=ptr[row];j<ptr[row+1];++j){
                    const Counts &a=item[ids[j]];
                    float *f=out+16*j+scale*8;
                    int left=a.count(lo[0],hi[0]),near=a.count(lo[1],hi[1]);
                    int exact=a.bin[w],after=a.count(lo[3],hi[3]);
                    int counts[]={left,near,exact,after,a.total-(left+near+exact+after),
                                  a.count(lo[5],hi[5])};
                    for(int k=0;k<6;++k){
                        float prior=1.5f+rate[k]*35;
                        f[k]=std::log((counts[k]+prior)/(rate[k]*a.total+prior));
                    }
                    f[6]=f[2]-.5f*(f[1]+f[3]);
                    f[7]=f[3]-f[1];
                }
            }
            for(int i=start;i<end;++i) change(order[i],1);
        }
    }
}
