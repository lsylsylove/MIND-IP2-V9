// Exact outcomes conditioned on co-displayed articles in previously completed visits.
// The compressed article numbers are used only as indices. Query rows are never added.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <array>
namespace {
constexpr int window=32768;
constexpr int stride=32768;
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
struct State {
    float g=0,h=0,q=0,n=0;
    float scaled_g=0,scaled_h=0,wide_g=0,wide_h=0;
    void add(const State& x){
        g+=x.g; h+=x.h; q+=x.q; n+=x.n;
        scaled_g+=x.scaled_g; scaled_h+=x.scaled_h;
        wide_g+=x.wide_g; wide_h+=x.wide_h;
    }
};
struct Pool {
    float weight=0;
    float val[8]={};
    void add(float w,const float* values){
        weight+=w;
        for(int k=0;k<8;++k)val[k]+=w*values[k];
    }
    void write(float* f)const{
        for(int k=0;k<8;++k)f[k]=val[k]/(weight+.5f);
    }
};
}
extern "C" void paired(int n,int na,const int *time,const int64_t *p,const int *ids,
        const int *order,const int *prev,const int64_t *off,const float *prob,const float *neural,
        const int64_t *dest,float *out){
    std::vector<int> blocks{0};
    while(blocks.back()<n){
        int stop=std::min(n,blocks.back()+stride);
        while(stop<n && time[order[stop]]==time[order[stop-1]])++stop;
        blocks.push_back(stop);
    }
    #pragma omp parallel for schedule(dynamic)
    for(int block=1;block<(int)blocks.size();++block){
        int start=blocks[block-1],stop=blocks[block],low=std::max(0,start-window);
        bool needed=false;
        for(int i=start;i<stop;++i)if(dest[order[i]]>=0){needed=true;break;}
        if(!needed)continue;
        while(low<start && low>0 && time[order[low]]==time[order[low-1]])++low;
        std::vector<int> index(na,-1);
        int m=0;
        auto eligible=[&](int r){return r>=0 && time[r]/86400>11 && p[r+1]-p[r]>2;};
        for(int i=low;i<stop;++i){
            int old=prev[order[i]];
            if(!eligible(old))continue;
            for(auto k=p[old];k<p[old+1];++k)if(index[ids[k]]<0)index[ids[k]]=m++;
        }
        std::vector<State> table(size_t(m)*m);
        std::vector<double> prior,post;
        std::vector<int> list;
        auto update=[&](int event,float sign){
            int r=prev[event];
            if(!eligible(r))return;
            int w=p[r+1]-p[r];
            prior.resize(w);post.resize(w);list.resize(w);
            double mass=0;
            for(int k=0;k<w;++k){
                double z=std::clamp(double(prob[off[event]+k]),1.e-6,.999999);
                mass+=z;
                prior[k]=std::exp(std::clamp(double(neural[p[r]+k]),-15.,15.));
                post[k]=prior[k]*z/(1-z);
                list[k]=index[ids[p[r]+k]];
            }
            normalize(prior,mass);normalize(post,mass);
            float scale=20.f/(w+10.f);
            for(int k=0;k<w;++k){
                float g=sign*float(post[k]-prior[k]),h=sign*float(prior[k]*(1-prior[k]));
                State x{g,h,sign*g*g,sign,scale*g,scale*h,w>40?g:0.f,w>40?h:0.f};
                State* row=table.data()+size_t(list[k])*m;
                for(int b:list)row[b].add(x);
            }
        };
        for(int i=low;i<start;++i)update(order[i],1.f);
        for(int begin=start,end;begin<stop;begin=end){
            int t=time[order[begin]];
            for(end=begin+1;end<stop && time[order[end]]==t;++end){}
            while(begin-low>window){
                int old=time[order[low]];
                do{update(order[low++],-1.f);}while(low<begin && time[order[low]]==old);
            }
            for(int i=begin;i<end;++i){
                int r=order[i];
                if(dest[r]<0)continue;
                int w=p[r+1]-p[r];
                list.resize(w);
                float mu=0;
                for(int j=0;j<w;++j){list[j]=index[ids[p[r]+j]];mu+=neural[p[r]+j];}
                mu/=w;
                for(int j=0;j<w;++j){
                    int a=list[j]; if(a<0)continue;
                    auto *row=table.data()+size_t(a)*m;
                    auto &all=row[a];
                    if(all.n<3 || all.h<=0)continue;
                    Pool avg,rare,comp,near;
                    float global=all.g/(all.h+.05f);
                    float scaled=all.scaled_g/(all.scaled_h+.05f);
                    float xg=w>40?all.wide_g:all.g-all.wide_g;
                    float xh=w>40?all.wide_h:all.h-all.wide_h;
                    float xglobal=xg/(xh+.05f);
                    for(int k=0;k<w;++k){
                        int b=list[k]; if(b<0 || a==b)continue;
                        auto &z=row[b]; if(z.n<1)continue;
                        float d=z.g-global*z.h;
                        float f=z.scaled_g-scaled*z.scaled_h;
                        float v=w>40?z.wide_g-xglobal*z.wide_h:(z.g-z.wide_g)-xglobal*(z.h-z.wide_h);
                        float pooled=std::max(0.f,z.q)+1.5f;
                        float norm=1.f/std::sqrt(pooled);
                        float freq=z.n/(all.n+1.f);
                        float vals[8]={d/pooled,d*norm,d/(12.f+z.q),f*norm,v*norm,
                                       (z.q-freq*all.q)/(all.q+3.f),
                                       (z.h-freq*all.h)/(all.h+3.f),z.g/pooled};
                        float conf=z.n/(z.n+5.f);
                        avg.add(1.f,vals);
                        rare.add(conf*(1.f-freq),vals);
                        comp.add(neural[p[r]+k]>mu+.75f?1.f:0.f,vals);
                        near.add(freq*freq,vals);
                    }
                    float* f=out+32*(dest[r]+j);
                    avg.write(f);rare.write(f+8);comp.write(f+16);near.write(f+24);
                }
            }
            for(int i=begin;i<end;++i)update(order[i],1.f);
        }
    }
}
