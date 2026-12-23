// Each previous page contributes to an article's reader profile only once
// the corresponding return has completed, strictly before the current row.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace {
constexpr int dim=160;
void normalize(std::vector<double>& odds, double mass){
    double lo=-32.,hi=32.;
    for(int k=0;k<20;++k){
        double mid=(lo+hi)/2,s=std::exp(mid),z=0.;
        for(double a:odds)z+=s*a/(1.+s*a);
        if(z<mass)lo=mid;else hi=mid;
    }
    double s=std::exp((lo+hi)/2.);
    for(double& a:odds)a=s*a/(1.+s*a);
}
struct alignas(64) Item {
    float grad[dim]={},variance[dim]={},target[dim]={},shown[dim]={};
    double g=0,v=0,sq=0,click=0,n=0;
    void add(const float *x,double p,double post,double obs){
        double delta=post-p,weight=p*(1.-p);
        g+=delta;v+=weight;sq+=delta*delta;click+=obs;n+=1;
        float a=delta,b=weight,c=obs;
        for(int i=0;i<dim;++i){
            grad[i]+=a*x[i];
            variance[i]+=b*x[i];
            target[i]+=c*x[i];
            shown[i]+=x[i];
        }
    }
    void read(const float *x,float *out) const{
        if (!n) {std::fill(out,out+18,0.f);return;}
        int offset=0;
        for(int j=0;j<3;++j){
            int end=offset+(j==1 ? 32 : 64);
            float r=0,b=0,h=0,m=0;
            for(int i=offset;i<end;++i){
                r+=grad[i]*x[i]; b+=variance[i]*x[i];
                h+=target[i]*x[i]; m+=shown[i]*x[i];
            }
            double centered=r-b*g/(v+.1);
            double surplus=h-m*click/n;
            out[0]=centered/(sq+5.);
            out[1]=centered/(sq+50.);
            out[2]=centered/std::sqrt(sq+2.);
            out[3]=surplus/(click+8.);
            out[4]=surplus/std::sqrt(click+2.);
            out[5]=m/(n+20.);
            out+=6;
            offset=end;
        }
    }
};
}
extern "C" void reader_response(int n,int articles,const int *time,const int64_t *p,
        const int *ids,const int *order,const int *prev,const int64_t *off,const float *prob,
        const float *neural,const float *profiles,const int64_t *dest,float *result){
    std::vector<Item> table(articles);
    std::vector<double> prior,post;
    for(int begin=0,end;begin<n;begin=end){
        int t=time[order[begin]];
        for(end=begin+1; end<n && time[order[end]]==t;++end){}
        if(t/86400<=11)continue;
        for(int i=begin;i<end;++i){
            int r=order[i];
            if(dest[r]<0)continue;
            const float *x=profiles+int64_t(r)*dim;
            for(auto j=p[r];j<p[r+1];++j)
                table[ids[j]].read(x,result+18*(dest[r]+j-p[r]));
        }
        for(int i=begin;i<end;++i){
            int r=order[i],old=prev[r];
            if(old<0 || time[old]/86400<=11)continue;
            const float *x=profiles+int64_t(old)*dim;
            int width=p[old+1]-p[old];
            prior.resize(width);post.resize(width);
            double mass=0.;
            for(int k=0;k<width;++k){
                double z=std::clamp(double(prob[off[r]+k]),1.e-6,.999999);
                mass+=z;
                prior[k]=std::exp(std::clamp(double(neural[p[old]+k]),-15.,15.));
                post[k]=prior[k]*z/(1.-z);
            }
            normalize(prior,mass); normalize(post,mass);
            for(int k=0;k<width;++k)
                table[ids[p[old]+k]].add(x,prior[k],post[k],prob[off[r]+k]);
        }
    }
}
