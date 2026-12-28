// Per-article updates computed only once both pages have been observed.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
namespace {
void normalize(std::vector<double>& odds,double mass){
    double lo=-32,hi=32;
    for(int i=0;i<24;++i){
        double x=.5*(lo+hi),s=std::exp(x),v=0;
        for(double w:odds)v+=w*s/(1+w*s);
        if(v<mass)lo=x;else hi=x;
    }
    double s=std::exp(.5*(lo+hi));
    for(auto& w:odds)w=w*s/(1+w*s);
}
struct State{
    double g=0,sq=0,e=0,var=0,inf=0,old=0,old2=0,extra=0,extra2=0,shift=0;
    void add(double x,double y,double z,double a,double b){
        double d=z-x,h=b-a,k=z-y;
        g+=d;sq+=d*d;e+=x;var+=x*(1-x);inf+=x*(1-x)-z*(1-z);
        old+=h;old2+=h*h;extra+=k;extra2+=k*k;shift+=x-a;
    }
    void decay(double f){
        g*=f;sq*=f;e*=f;var*=f;inf*=f;old*=f;old2*=f;extra*=f;extra2*=f;shift*=f;
    }
    void emit(float* f)const{
        double den=.5*(sq+std::max(0.,inf)), b=std::sqrt(2+sq);
        f[0]=g/(den+2);f[1]=g/(den+12);f[2]=g/b;f[3]=g/(var+2);
        f[4]=std::log((e+g+2)/(e+2));
        f[5]=(g-old)/b;f[6]=g/b-old/std::sqrt(2+old2);
        f[7]=(g-old)/(sq+2);f[8]=extra/b;f[9]=extra/std::sqrt(1+extra2);
        f[10]=shift/b;f[11]=old/std::sqrt(2+old2);
        f[12]=std::log1p(sq);f[13]=(inf-sq)/(var+2);
        f[14]=std::log((sq+2)/(old2+2));f[15]=std::log1p(extra2);
    }
};
struct Item{
    State all,recent;
    int last=0;
    void age(int t){if(t>last){recent.decay(std::exp((last-t)/1800.));last=t;}}
};
}
extern "C" void innovation(int n,int m,const int* t,const int64_t* p,const int* c,
        const int* order,const int* prev,const int64_t* off,const float* obs,
        const float* neural,const float* predicted,const int64_t* dest,float* out){
    std::vector<Item> table(m);
    std::vector<double> a,b;
    for(int i=0,end;i<n;i=end){
        int time=t[order[i]];
        for(end=i+1;end<n && t[order[end]]==time;++end){}
        if(time/86400<14)continue;
        for(int j=i;j<end;++j){
            int r=order[j];
            if(dest[r]<0)continue;
            for(auto q=p[r];q<p[r+1];++q){
                auto& item=table[c[q]];
                item.age(time);
                auto x=out+32*(dest[r]+q-p[r]);
                item.all.emit(x);item.recent.emit(x+16);
            }
        }
        for(int j=i;j<end;++j){
            int r=order[j],v=prev[r];
            if(v<0 || t[v]/86400<14)continue;
            int w=p[v+1]-p[v];
            a.resize(w);b.resize(w);
            double mass=0;
            for(int k=0;k<w;++k){
                auto z=std::clamp(double(obs[off[r]+k]),1.e-6,.999999);
                a[k]=std::exp(std::clamp(double(neural[p[v]+k]),-15.,15.));
                b[k]=a[k]*z/(1-z);mass+=z;
            }
            normalize(a,mass);normalize(b,mass);
            for(int k=0;k<w;++k){
                auto x=predicted+3*(off[r]+k);
                auto& item=table[c[p[v]+k]];
                item.age(time);
                item.all.add(x[0],x[1],x[2],a[k],b[k]);
                item.recent.add(x[0],x[1],x[2],a[k],b[k]);
            }
        }
    }
}
