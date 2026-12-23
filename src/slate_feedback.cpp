// Conditional article-response calibration using strictly earlier return events.
// Map each displayed set to a fixed, order-independent random feature vector.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <array>
namespace {
constexpr int D=128;
using Vec=std::array<float,D>;
struct Bin {
    float g=0,v=0,s=0;
    void add(float delta,float weight) {
        g+=delta; v+=weight; s+=delta*delta;
    }
    void read(const Bin& all,float* out) const {
        float d=g-v*all.g/(all.v+.25f);
        out[0]=d/(s+3.f); out[1]=d/std::sqrt(s+5.f);
        out[2]=g/(s+3.f); out[3]=std::log1p(s);
    }
};
struct alignas(64) Record {
    Vec grad{},var{},squares{};
    Bin global,fine[11],coarse[4],length[4];
    void add(const Vec& x,float d,float v,int b,int c,int h){
        global.add(d,v); fine[b].add(d,v); coarse[c].add(d,v); length[h].add(d,v);
        for(int j=0;j<D;++j){
            grad[j]+=d*x[j];var[j]+=v*x[j];squares[j]+=d*d*x[j];
        }
    }
    void read(const Vec& x,int b,int c,int h,float* out) const{
        if(!global.v)return;
        float g=0,v=0,s=0;
        for(int j=0;j<D;++j){
            g+=grad[j]*x[j];v+=var[j]*x[j];s+=squares[j]*x[j];
        }
        float d=g-v*global.g/(global.v+.25f);
        s=std::max(0.f,s);
        out[0]=d/(s+3.f);out[1]=d/(s+25.f);out[2]=d/std::sqrt(s+3.f);
        out[3]=g/(s+3.f);out[4]=std::log1p(s);out[5]=v/(global.v+1.f);
        out[6]=d/(global.s+5.f);out[7]=d/std::sqrt(global.s+2.f);
        fine[b].read(global,out+8);coarse[c].read(global,out+12);length[h].read(global,out+16);
    }
};
void normalize(std::vector<double>& odds,double mass){
    double lo=-32.,hi=32.;
    for(int k=0;k<20;++k){
        double mid=(lo+hi)/2,s=std::exp(mid),z=0.;
        for(double a:odds)z+=s*a/(1.+s*a);
        if(z<mass)lo=mid;else hi=mid;
    }
    double s=std::exp((lo+hi)/2.);
    for(double& a:odds)a=s*a/(1.+s*a);
}
}
extern "C" void slate_feedback(int n,int na,const int *time,const int *length,const int64_t *p,
        const int *ids,const int *order,const int *prev,const int64_t *off,const float *prob,
        const float *neural,const float *embedding,const int64_t *dest,float *result){
    std::vector<Record> table(na);
    std::vector<double> prior,post;
    int limits[]={2,4,7,12,20,30,45,60,80,110};
    auto process=[&](int r,int event){
        int w=p[r+1]-p[r];
        Vec x{};
        for(auto j=p[r];j<p[r+1];++j){
            const float *e=embedding+D*ids[j];
            for(int i=0;i<D;++i)x[i]+=e[i];
        }
        float norm=0;
        for(float a:x)norm+=a*a;
        norm=1.f/std::sqrt(norm+1.e-7f);
        for(float& a:x)a*=norm;
        int b=std::lower_bound(limits,limits+10,w)-limits;
        int c=(w>5)+(w>20)+(w>50);
        int h=(length[r]>0)+(length[r]>8)+(length[r]>35);
        if(event<0){
            for(int j=0;j<w;++j)table[ids[p[r]+j]].read(x,b,c,h,result+20*(dest[r]+j));
            return;
        }
        prior.resize(w);post.resize(w);
        double mass=0.;
        for(int j=0;j<w;++j){
            double z=std::clamp(double(prob[off[event]+j]),1.e-6,.999999);
            mass+=z;
            prior[j]=std::exp(std::clamp(double(neural[p[r]+j]),-15.,15.));
            post[j]=prior[j]*z/(1.-z);
        }
        normalize(prior,mass);normalize(post,mass);
        for(int j=0;j<w;++j){
            float d=post[j]-prior[j],v=prior[j]*(1.-prior[j]);
            table[ids[p[r]+j]].add(x,d,v,b,c,h);
        }
    };
    for(int begin=0,end;begin<n;begin=end){
        int t=time[order[begin]];
        for(end=begin+1;end<n && time[order[end]]==t;++end){}
        if(t/86400<=11)continue;
        for(int i=begin;i<end;++i)if(dest[order[i]]>=0)process(order[i],-1);
        for(int i=begin;i<end;++i){
            int r=order[i],old=prev[r];
            if(old>=0 && time[old]/86400>11)process(old,r);
        }
    }
}
