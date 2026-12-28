// Article-specific sensitivity to predicted interest and prior exposures.
// Returns enter the online estimator only after their timestamp group completes.
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace {
constexpr int D=8;
using Vec=std::array<double,D>;
struct Stats {
    double g=0,h=0,q=0,n=0;
    Vec x{},xx{},gx{},qx{};
    void add(const Vec& v,double residual,double weight){
        g+=residual; h+=weight; q+=residual*residual; ++n;
        for(int k=0;k<D;++k){
            x[k]+=v[k]*weight; xx[k]+=v[k]*v[k]*weight;
            gx[k]+=residual*v[k]; qx[k]+=residual*residual*v[k];
        }
    }
    void query(const Vec& v,float *f)const{
        if(n<3 || h<1.e-6)return;
        for(int k=0;k<D;++k){
            double m=x[k]/h, dev=std::clamp(v[k]-m,-4.,4.);
            double var=std::max(0.,xx[k]-m*x[k]);
            double d=gx[k]-g*m;
            f[0]=dev*d/(var+2.);
            f[1]=dev*d/(var+25.);
            f[2]=dev*d/std::sqrt(var+5.);
            f[3]=dev*(qx[k]-m*q)/(q+5.);
            f[4]=dev*g/(h+5.);
            f[5]=dev*std::sqrt(var/(var+5.));
            f+=6;
        }
    }
};
void normalize(std::vector<double>& odds,double mass){
    double lo=-32.,hi=32.;
    for(int k=0;k<22;++k){
        double mid=(lo+hi)/2,s=std::exp(mid),z=0.;
        for(double a:odds)z+=s*a/(1.+s*a);
        if(z<mass)lo=mid;else hi=mid;
    }
    double s=std::exp((lo+hi)/2.);
    for(double& a:odds)a=s*a/(1.+s*a);
}
}
extern "C" void response(int n,int na,const int *time,const int64_t *p,const int *ids,
        const int *order,const int *prev,const int64_t *off,const float *prob,const float *neural,
        const float *context,const int64_t *dest,float *result){
    std::vector<Stats> table(na);
    std::vector<double> prior,post;
    auto process=[&](int r,int event){
        int w=p[r+1]-p[r];
        if(w<=2)return;
        double avg=0,mass=0;
        prior.resize(w);post.resize(w);
        for(int j=0;j<w;++j){
            double z=std::clamp(double(neural[p[r]+j]),-15.,15.);
            avg+=z;
            if(event>=0){
                double obs=std::clamp(double(prob[off[event]+j]),1.e-6,.999999);
                mass+=obs;prior[j]=std::exp(z);post[j]=prior[j]*obs/(1.-obs);
            }
        }
        if(event>=0){normalize(prior,mass);normalize(post,mass);}
        avg/=w;
        for(int j=0;j<w;++j){
            int64_t i=p[r]+j;
            const float* f=context+5*i;
            double rel=std::clamp(neural[i]-avg,-4.,4.);
            Vec v={rel,std::max(0.,rel-1.),f[0],f[1],f[2],f[3],std::min(3.,2.*f[4]),std::log(w/30.)};
            Stats &a=table[ids[i]];
            if(event<0)a.query(v,result+48*(dest[r]+j));
            else a.add(v,post[j]-prior[j],prior[j]*(1.-prior[j]));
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
