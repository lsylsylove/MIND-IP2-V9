// Accumulate evidence about article-level score bias from earlier completed
// visits. A return can be informative for just one part of a large page.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
struct Mass {
    double grad=0, info=0, var=0, sq=0, seen=0, expected=0;
    void update(double p,double post,double q,double w){
        double d=post-p;
        grad+=w*d;
        info+=w*(p*(1-p)-post*(1-post));
        var+=w*p*(1-p);
        sq+=w*d*d;
        seen+=w*post;
        expected+=w*p;
    }
    void decay(double f) {
        grad*=f; info*=f; var*=f; sq*=f; seen*=f; expected*=f;
    }
    void write(float* a) const {
        double denom=.5*(sq+std::max(0.,info));
        a[0]=grad/(denom+2);
        a[1]=grad/(denom+12);
        a[2]=grad/(var+2);
        a[3]=std::log((seen+2)/(expected+2));
        a[4]=std::log1p(denom)*.2;
        a[5]=std::log1p(var)*.2;
        a[6]=(info-sq)/(var+5);
        a[7]=grad/std::sqrt(denom+4)*.25;
    }
};
struct State {
    Mass all,conf,shortterm,informative;
    int last=0;
    void age(int t){
        if(last<t) {shortterm.decay(std::exp((last-t)/3600.));last=t;}
    }
};
void normalize(std::vector<double>& odds,double mass) {
    double lo=-32,hi=32;
    for(int k=0;k<24;k++){
        double mid=(lo+hi)*.5,s=std::exp(mid),total=0;
        for(double x:odds)total+=s*x/(1+s*x);
        if(total<mass)lo=mid;else hi=mid;
    }
    double s=std::exp((lo+hi)*.5);
    for(double& x:odds)x=s*x/(1+s*x);
}
}

extern "C" void return_evidence(int n,int articles,const int* time,
    const int64_t* p,const int* ids,const int* order,const int* prev,
    const int64_t* off,const float* prob,const float* neural,float* out) {
    std::vector<State> state(articles);
    std::vector<double> prior,post;
    for(int begin=0,end;begin<n;begin=end){
        int t=time[order[begin]];
        for(end=begin+1;end<n && time[order[end]]==t;++end){}
        if(t/86400<=11)continue;
        for(int i=begin;i<end;++i){
            int r=order[i];
            for(auto j=p[r];j<p[r+1];++j){
                auto& a=state[ids[j]];
                a.age(t);
                auto f=out+32*j;
                a.all.write(f);a.conf.write(f+8);a.shortterm.write(f+16);a.informative.write(f+24);
            }
        }
        for(int i=begin;i<end;++i){
            int r=order[i],old=prev[r];
            if(old<0 || time[old]/86400<=11)continue;
            int width=p[old+1]-p[old];
            prior.resize(width);post.resize(width);
            double mass=0,sq=0;
            for(int k=0;k<width;++k){
                double z=std::clamp(double(prob[off[r]+k]),1.e-6,.999999);
                mass+=z;sq+=z*z;
                prior[k]=std::exp(std::clamp(double(neural[p[old]+k]),-15.,15.));
                post[k]=prior[k]*z/(1-z);
            }
            normalize(prior,mass);
            normalize(post,mass);
            double conf=std::max(0.,(sq/mass-mass/width)/std::max(1.e-6,1.-mass/width));
            for(int k=0;k<width;++k) {
                auto& a=state[ids[p[old]+k]];
                a.age(t);
                double x=prior[k],y=post[k],z=prob[off[r]+k];
                a.all.update(x,y,z,1);
                a.conf.update(x,y,z,conf);
                a.shortterm.update(x,y,z,1);
                if(t-time[old]<=1200)a.informative.update(x,y,z,1);
            }
        }
    }
}
