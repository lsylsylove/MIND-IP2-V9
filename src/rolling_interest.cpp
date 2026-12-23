// Each query sees earlier completed visits from the same user only.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
namespace {
constexpr int D=128;
struct Obs {int article; float weight[3];};
void norm(std::vector<double>& odds,double mass){
    double lo=-30.,hi=30.;
    for(int k=0;k<22;++k){
        double mid=(lo+hi)/2.,s=std::exp(mid),sum=0.;
        for(double a:odds)sum+=s*a/(1.+s*a);
        if(sum<mass)lo=mid;else hi=mid;
    }
    double s=std::exp((lo+hi)/2.);
    for(double& a:odds)a=s*a/(1.+s*a);
}
}
extern "C" void rolling_interest(int count,int firstday,const int* uid,const int* t,
    const int64_t* ptr,const int* ids,const int* order,const int* previous,
    const int64_t* off,const float* obs,const float* prior,const float* emb,
    const int* meta,const int64_t* dest,float* out){
    std::vector<Obs> past;
    std::vector<double> a,b;
    float mass=0;
    for(int i=0,e;i<count;i=e){
        int r=order[i];
        for(e=i+1;e<count && uid[order[e]]==uid[r] && t[order[e]]==t[r];++e){}
        if(!i || uid[order[i-1]]!=uid[r]){past.clear();mass=0;}
        if(t[r]/86400<firstday)continue;
        for(int j=i;j<e && !past.empty();++j){
            int q=order[j];
            if(dest[q]<0)continue;
            for(auto k=ptr[q];k<ptr[q+1];++k){
                int x=ids[k];
                auto f=out+12*(dest[q]+k-ptr[q]);
                for(const auto& h:past){
                    if(h.article==x)continue;
                    const float *v=emb+D*x,*u=emb+D*h.article;
                    float dot=0;
                    for(int d=0;d<D;++d)dot+=v[d]*u[d];
                    for(int m=0;m<3;++m){
                        auto o=f+4*m;
                        o[0]+=h.weight[m]*dot;
                        o[1]+=h.weight[m]*(meta[2*x]==meta[2*h.article]);
                        o[2]+=h.weight[m]*(meta[2*x+1]==meta[2*h.article+1]);
                        o[3]+=h.weight[m]*std::max(0.f,dot)*std::max(0.f,dot);
                    }
                }
                float scale=1.f/std::sqrt(2.f+mass);
                for(int m=0;m<12;++m)f[m]*=scale;
            }
        }
        for(int j=i;j<e;++j){
            int q=order[j],old=previous[q];
            if(old<0 || t[old]/86400<firstday)continue;
            int w=ptr[old+1]-ptr[old];
            a.resize(w);b.resize(w);
            double total=0;
            for(int k=0;k<w;++k){
                double v=std::clamp(double(obs[off[q]+k]),1.e-6,.999999);
                total+=v;
                a[k]=std::exp(std::clamp(double(prior[ptr[old]+k]),-12.,12.));
                b[k]=a[k]*v/(1.-v);
            }
            norm(a,total);norm(b,total);
            for(int k=0;k<w;++k){
                Obs term;
                term.article=ids[ptr[old]+k];
                term.weight[0]=b[k]-a[k];
                term.weight[1]=b[k]-total/w;
                term.weight[2]=obs[off[q]+k]-total/w;
                past.push_back(term);
            }
            mass+=total;
        }
    }
}
