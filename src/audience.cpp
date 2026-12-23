// Rolling distribution of slate sizes for an article. Strictly preceding events only.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Audience {
    int n=0, bucket[8]={};
    double inv=0, width=0, history=0;
    void change(int k, double w, double iw, double h, int sign) {
        bucket[k]+=sign;
        n+=sign;
        inv+=sign*iw;
        width+=sign*w;
        history+=sign*h;
    }
};

extern "C" void audience(int n,int articles,const int *times,const int *history,
                         const int64_t *ptr,const int *cand,const int *order,
                         const int *, float *features) {
    constexpr int dim=24;
    const int windows[2]={1800,21600};
    const int cut[7]={5,10,15,22,35,55,90};
    std::vector<int> bucket(n);
    for(int r=0;r<n;++r)
        bucket[r]=std::lower_bound(cut,cut+7,ptr[r+1]-ptr[r])-cut;
    for(int k=0;k<2;++k) {
        std::vector<Audience> stats(articles);
        Audience global;
        auto update=[&](int r,int sign) {
            int b=bucket[r];
            double w=ptr[r+1]-ptr[r], iw=1/w, lw=std::log(w), h=std::log1p(history[r]);
            global.change(b,lw,iw,h,sign*int(w));
            for(auto j=ptr[r];j<ptr[r+1];++j)
                stats[cand[j]].change(b,lw,iw,h,sign);
        };
        int low=0;
        for(int begin=0,end;begin<n;begin=end) {
            int t=times[order[begin]];
            for(end=begin+1;end<n && times[order[end]]==t;++end) {}
            while(low<begin && times[order[low]]<t-windows[k]) update(order[low++],-1);
            double priors[8];
            for(int b=0;b<8;++b) priors[b]=(global.bucket[b]+1.)/(global.n+8.);
            for(int i=begin;i<end;++i) {
                int r=order[i];
                for(auto j=ptr[r];j<ptr[r+1];++j) {
                    float *f=features+dim*j+12*k;
                    auto &a=stats[cand[j]];
                    for(int b=0;b<8;++b)
                        f[b]=std::log((a.bucket[b]+priors[b]*50+1)/((a.n+50)*priors[b]+1));
                    double scale=a.n/double(std::max(1,global.n));
                    f[8]=(a.inv-global.inv*scale)*30/(a.n+50);
                    f[9]=(a.width-global.width*scale)/(a.n+50);
                    f[10]=(a.history-global.history*scale)/(a.n+50);
                    f[11]=f[bucket[r]];
                }
            }
            for(int i=begin;i<end;++i) update(order[i],1);
        }
    }
}
