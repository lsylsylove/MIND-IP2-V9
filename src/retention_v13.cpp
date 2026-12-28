// For each article on a completed previous page, estimate retention among
// earlier transitions by *other* readers. The target article is left out of
// both overlap measurements, including when it reappears on the second page.
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cmath>
namespace {
struct Stats {
    double n=0,yes=0,sq=0;
    void add(double w,int k){n+=w;yes+=k*w;sq+=w*w;}
    void emit(float* x) const {
        x[0]=(yes+.1)/(n+.2);
        x[1]=std::log1p(n);
        x[2]=std::log1p(n*n/(sq+1e-10));
    }
};
}
extern "C" void retention(int n,int articles,const int* time,const int* uid,
    const int64_t* p,const int* ids,const int* order,const int* prev,
    const int64_t* off,const float* seen,float* out) {
    // Each article owns an independent, time-ordered list of completed returns.
    struct Entry {int r; int64_t j;};
    std::vector<std::vector<Entry>> by_id(articles);
    for(int i=0;i<n;++i){
        int r=order[i],a=prev[r];
        if(a<0)continue;
        for(int64_t j=p[a];j<p[a+1];++j)
            by_id[ids[j]].push_back({r,off[r]+j-p[a]});
    }
    #pragma omp parallel num_threads(14)
    {
        std::vector<int> left(articles,-1),right(articles,-1);
        int stamp=-1;
        #pragma omp for schedule(dynamic,16)
        for(int id=0;id<articles;++id){
            auto& v=by_id[id];
            int end=0;
            for(int i=0;i<(int)v.size();++i) {
                int r=v[i].r,a=prev[r],t=time[r],s=time[a];
                if(t/86400<12)continue;
                while(end<i && time[v[end].r]<t)++end;
                ++stamp;
                for(auto j=p[a];j<p[a+1];++j)left[ids[j]]=stamp;
                for(auto j=p[r];j<p[r+1];++j)right[ids[j]]=stamp;
                left[id]=right[id]=-1;
                int width=p[a+1]-p[a]-1,next=p[r+1]-p[r]-int(seen[v[i].j]);
                Stats all,shortgap,before,after,both,close;
                double maxsim=0,kept=0;
                for(int u=end-1;u>=std::max(0,end-96);--u){
                    auto e=v[u];
                    int b=e.r,h=prev[b],gap=time[b]-time[h];
                    if(t-time[b]>10800)break;
                    if(uid[b]==uid[r])continue;
                    int y=seen[e.j];
                    int l=0,q=0;
                    for(auto j=p[h];j<p[h+1];++j)l+=left[ids[j]]==stamp;
                    for(auto j=p[b];j<p[b+1];++j)q+=right[ids[j]]==stamp;
                    int wa=p[h+1]-p[h]-1,wb=p[b+1]-p[b]-y;
                    double f=double(l*l)/std::max(1,width*wa);
                    double g=double(q*q)/std::max(1,next*wb);
                    double z=double(std::min(gap,t-s)+30)/(std::max(gap,t-s)+30);
                    double w=600./(600.+t-time[b]+std::abs(time[h]-s));
                    double sim=f*g;
                    all.add(1,y);shortgap.add(z*z*w,y);
                    before.add(f*f*z,y);after.add(g*g*z,y);both.add(sim*sim,y);
                    close.add(sim*z*w,y);
                    if(sim>maxsim){maxsim=sim;kept=y;}
                }
                auto dst=out+20*v[i].j;
                all.emit(dst);shortgap.emit(dst+3);before.emit(dst+6);
                after.emit(dst+9);both.emit(dst+12);close.emit(dst+15);
                dst[18]=maxsim;dst[19]=kept*maxsim;
            }
        }
    }
}
