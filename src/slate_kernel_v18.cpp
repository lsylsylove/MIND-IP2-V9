// Response of earlier readers matched by the other items on the page.
// A return becomes visible strictly after its completion time. Readers
// never supply their own evidence, even if they have several past visits.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace {
constexpr int K=1024, stride=16384;
void normalize(std::vector<double>& odds,double mass){
    double lo=-32,hi=32;
    for(int k=0;k<22;++k){
        double mid=(lo+hi)*.5,s=std::exp(mid),z=0;
        for(double a:odds)z+=s*a/(1+s*a);
        if(z<mass)lo=mid;else hi=mid;
    }
    double s=std::exp((lo+hi)*.5);
    for(double& a:odds)a=s*a/(1+s*a);
}
struct Evidence {int index; float g,h,q;};
struct Pool {
    float g=0,h=0,q=0,n=0;
    void add(const Evidence &a,float x){
        g+=a.g*x; h+=a.h*x; q+=a.q*x; n+=x;
    }
    void write(const Pool &base,float *f)const{
        if(n==0)return;
        float frac=h/(base.h+.05f);
        float centered=g-base.g*frac;
        float ratio=n/(base.n+1.f);
        f[0]=centered/(q+1.f);
        f[1]=centered/(q+8.f);
        f[2]=centered/std::sqrt(q+1.f);
        f[3]=centered/(h+1.f);
        f[4]=(g-base.g*ratio)/(q+2.f);
        f[5]=g/(q+2.f);
        f[6]=(q-ratio*base.q)/(base.q+2.f);
        f[7]=std::log1p(n);
    }
};
struct Kernel {float sim,close,sub,depth;};
}
extern "C" void matched(int n,int na,const int *time,const int64_t *p,const int *ids,
        const int *order,const int *prev,const int64_t *off,const float *prob,const float *neural,
        const int *user,const int64_t *dest,float *out){
    std::vector<int> events,queries,boundary(n);
    for(int i=0,end;i<n;i=end){
        int t=time[order[i]];
        for(end=i+1;end<n && time[order[end]]==t;++end){}
        for(int k=i;k<end;++k){
            int r=order[k];
            if(dest[r]>=0){queries.push_back(r);boundary[r]=events.size();}
        }
        for(int k=i;k<end;++k){
            int r=order[k],old=prev[r];
            if(old>=0 && time[old]/86400>11 && p[old+1]-p[old]>2)events.push_back(r);
        }
    }
    #pragma omp parallel for schedule(dynamic)
    for(int start=0;start<(int)queries.size();start+=stride){
        int stop=std::min(start+stride,(int)queries.size());
        int low=std::max(0,boundary[queries[start]]-K),high=boundary[queries[stop-1]];
        std::vector<std::vector<Evidence>> index(na);
        std::vector<int> first(na),last(na);
        std::vector<int> widths(high-low),owners(high-low),counts(high-low);
        std::vector<Kernel> wt(high-low);
        std::vector<double> a,b;
        for(int k=low;k<high;++k){
            int event=events[k],old=prev[event],width=p[old+1]-p[old];
            widths[k-low]=width;owners[k-low]=user[event];
            a.resize(width);b.resize(width);
            double mass=0;
            for(int j=0;j<width;++j){
                double q=std::clamp(double(prob[off[event]+j]),1.e-6,.999999);
                mass+=q;
                a[j]=std::exp(std::clamp(double(neural[p[old]+j]),-15.,15.));
                b[j]=a[j]*q/(1.-q);
            }
            normalize(a,mass);normalize(b,mass);
            for(int j=0;j<width;++j){
                float g=b[j]-a[j];
                index[ids[p[old]+j]].push_back({k-low,g,float(a[j]*(1.-a[j])),g*g});
            }
        }
        for(int i=start;i<stop;++i){
            int r=queries[i],w=p[r+1]-p[r],hi=boundary[r]-low,lo=std::max(0,hi-K);
            while(lo<hi && lo+low>0 && time[events[low+lo]]==time[events[low+lo-1]])++lo;
            if(lo>=hi || w<=2)continue;
            std::fill(counts.begin()+lo,counts.begin()+hi,0);
            for(auto j=p[r];j<p[r+1];++j){
                int id=ids[j];
                const auto &list=index[id];
                auto &u=first[id],&v=last[id];
                while(u<int(list.size()) && list[u].index<lo)++u;
                if(v<u)v=u;
                while(v<int(list.size()) && list[v].index<hi)++v;
                for(int k=u;k<v;++k)++counts[list[k].index];
            }
            for(int k=lo;k<hi;++k){
                int count=counts[k]-1;
                if(count<1 || owners[k]==user[r]){wt[k]={};continue;}
                float s=widths[k]-1.f,t=w-1.f;
                float sim=float(count)*count/(s*t);
                float sub=count/std::min(s,t),s2=sub*sub;
                float depth=(s<=t*.75f?1.f:0.f);
                wt[k]={sim,sim*sim*sim,s2*s2*s2,depth*s2*s2};
            }
            for(auto j=p[r];j<p[r+1];++j){
                int id=ids[j];const auto& list=index[id];
                Pool base,normal,close,subset,shorter;
                for(int k=first[id];k<last[id];++k){
                    const auto &a=list[k];int q=a.index;
                    if(owners[q]==user[r])continue;
                    base.add(a,1.f);
                    const auto& h=wt[q];
                    normal.add(a,h.sim); close.add(a,h.close);
                    subset.add(a,h.sub); shorter.add(a,h.depth);
                }
                float* f=out+32*(dest[r]+j-p[r]);
                normal.write(base,f);close.write(base,f+8);subset.write(base,f+16);shorter.write(base,f+24);
            }
        }
    }
}
