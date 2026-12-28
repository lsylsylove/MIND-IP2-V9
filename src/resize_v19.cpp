// Forward and backward retention across previously completed changes in list size.
// The endpoint opposite to the target page determines the width comparison.
// Each query is read before any complete transition at the same timestamp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
struct Moments {
    float delta=0,info=0,sq=0,n=0;
    void add(float residual,float var,float weight) {
        delta+=weight*residual;info+=weight*var;sq+=weight*residual*residual;n+=weight;
    }
    void scale(float x){delta*=x;info*=x;sq*=x;n*=x;}
    float effect()const{return delta/(info+sq+3.f);}
};
struct Bin {
    Moments forward,backward;
    void scale(float x){forward.scale(x);backward.scale(x);}
    void write(float* f)const{
        float a=forward.effect(),b=backward.effect();
        float d=forward.delta+backward.delta;
        float v=forward.info+backward.info+forward.sq+backward.sq;
        f[0]=a;f[1]=b;f[2]=d/(v+15.f);
        f[3]=d/std::sqrt(v+4.f);
        f[4]=(b-a)*std::sqrt((forward.info+backward.info)/(v+1.f));
        f[5]=(forward.sq-backward.sq)/(v+3.f);
        f[6]=std::log((forward.n+8.f)/(backward.n+8.f));
        f[7]=std::log1p(v);
    }
};
struct Stat {
    int last=0;Bin bins[4];
    void age(int t){
        if(last && last<t){
            float a=std::exp((last-t)/7200.f);
            for(auto& b:bins)b.scale(a);
        }
        last=t;
    }
};
}
extern "C" void resize_signals(int n,int na,const int *time,const int64_t *p,const int *ids,
        const int *order,const int *prev,const int64_t *dest,float *out){
    std::vector<Stat> table(na);
    std::vector<int> mark(na,-1),other(na,-1);
    for(int first=0,end;first<n;first=end){
        int t=time[order[first]];
        for(end=first+1;end<n && time[order[end]]==t;++end){}
        // Materialize decay on reads without mutating the shared history.
        for(int i=first;i<end;++i){
            int r=order[i]; if(dest[r]<0)continue;
            for(auto j=p[r];j<p[r+1];++j){
                auto cur=table[ids[j]];
                if(!cur.last)continue;
                cur.age(t);
                float* f=out+32*(dest[r]+j-p[r]);
                for(int k=0;k<4;++k)cur.bins[k].write(f+8*k);
            }
        }
        for(int i=first;i<end;++i){
            int r=order[i],old=prev[r];
            if(old<0 || time[r]-time[old]>3600)continue;
            int w=p[r+1]-p[r],m=p[old+1]-p[old];
            if(w<3 || m<3)continue;
            int kept=0;
            for(auto j=p[r];j<p[r+1];++j)mark[ids[j]]=r;
            for(auto j=p[old];j<p[old+1];++j){other[ids[j]]=r;kept+=mark[ids[j]]==r;}
            if(kept<2)continue;
            float gap=1.f/(1.f+(t-time[old])/1200.f);
            auto apply=[&](int page,int size,int alt,const std::vector<int>& present,bool forward){
                int bucket=2*alt<=size?0:5*alt<4*size?1:4*alt<=5*size?2:3;
                for(auto j=p[page];j<p[page+1];++j){
                    int id=ids[j],hit=present[id]==r;
                    float a=kept-hit;
                    float along=(a+.5f)/(size+1.f),weight=gap*a/(std::min(size,alt)-1.f);
                    auto &st=table[id];st.age(t);
                    auto &s=st.bins[bucket];
                    (forward?s.forward:s.backward).add(hit-along,along*(1-along),weight);
                }
            };
            apply(old,m,w,mark,true);
            apply(r,w,m,other,false);
        }
    }
}
