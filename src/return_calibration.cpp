// Compare estimates from completed returns with the original impression's
// neural prior. Only earlier completed visits can shift an article score.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>

namespace {
struct Evidence {
    double direct=0,combined=0,var=0,quality=0;
    void update(double prior,double likelihood,double adjusted,double w) {
        direct+=w*(likelihood-prior);
        combined+=w*(adjusted-prior);
        var+=w*prior*(1.-prior);
        quality+=w;
    }
    void read(float *v) const {
        v[0]=direct/(var+2);
        v[1]=combined/(var+2);
        v[2]=direct/(var+12);
        v[3]=combined/(var+12);
    }
};
struct State {Evidence all,strong,short_gap,large;};

// Shift log odds uniformly to give a specified expected number of clicks.
void calibrate(double* odds,int width,double target) {
    double lo=-32,hi=32;
    for(int k=0;k<25;++k) {
        double s=std::exp((lo+hi)*.5),sum=0;
        for(int i=0;i<width;++i) sum+=s*odds[i]/(1+s*odds[i]);
        if(sum<target) lo=(lo+hi)*.5;
        else hi=(hi+lo)*.5;
    }
    double s=std::exp((lo+hi)*.5);
    for(int i=0;i<width;++i) odds[i]=s*odds[i]/(1+s*odds[i]);
}
}

extern "C" void calibrate_returns(int n,int articles,const int *time,
                                   const int64_t *p,const int *ids,const int *order,
                                   const int *prev,const int64_t *off,const float *prob,
                                   const float *neural,float *out) {
    std::vector<State> stats(articles);
    std::vector<double> prior,posterior;
    for(int start=0,end;start<n;start=end){
        int t=time[order[start]];
        for(end=start+1;end<n && time[order[end]]==t;++end){}
        if(t/86400<=11) continue;
        for(int i=start;i<end;++i){
            int r=order[i];
            for(auto j=p[r];j<p[r+1];++j){
                auto &a=stats[ids[j]]; float *f=out+16*j;
                a.all.read(f); a.strong.read(f+4); a.short_gap.read(f+8); a.large.read(f+12);
            }
        }
        for(int i=start;i<end;++i){
            int r=order[i],old=prev[r];
            if(old<0 || time[old]/86400<=11) continue;
            int width=p[old+1]-p[old];
            prior.resize(width);posterior.resize(width);
            double mass=0,sq=0;
            for(int k=0;k<width;++k){
                double z=std::clamp(double(prob[off[r]+k]),.00001,.99999);
                mass+=z;sq+=z*z;
                prior[k]=std::exp(std::clamp(double(neural[p[old]+k]),-15.,15.));
                posterior[k]=prior[k]*z/(1-z);
            }
            calibrate(prior.data(),width,mass);
            calibrate(posterior.data(),width,mass);
            double w=sq/mass;
            for(int k=0;k<width;++k){
                auto &a=stats[ids[p[old]+k]];
                double z=prob[off[r]+k];
                a.all.update(prior[k],z,posterior[k],1);
                a.strong.update(prior[k],z,posterior[k],w);
                if(t-time[old]<1200) a.short_gap.update(prior[k],z,posterior[k],1);
                if(width>10) a.large.update(prior[k],z,posterior[k],1);
            }
        }
    }
}
