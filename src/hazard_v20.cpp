// Censored return-time experiment. A page only contributes when its full
// observation horizon is strictly earlier than the current impression.
// Eligibility and risk bins depend exclusively on the reader's prefix.
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cmath>
namespace {
constexpr int H=4;
constexpr int window[]={90,300,1200,3600};
struct Bin {
    double n=0,y=0;
    void add(bool hit){n++;y+=hit;}
};
struct State {
    int last=0;
    float n=0,b=0,g=0,p=0,h=0,e=0,r=0,s=0;
    void age(int t){
        if(last && last<t){
            float w=std::exp((last-t)/10800.f);
            n*=w;b*=w;g*=w;p*=w;h*=w;e*=w;r*=w;s*=w;
        }
        last=t;
    }
    void add(float x,float prior,float mean,float var,float rank){
        n+=1; b+=x;
        float dev=prior-mean;
        g+=x*dev; p+=dev;
        h+=dev*dev*var;
        e+=x*prior;
        r+=x*rank;
        s+=rank;
    }
    void emit(float *f)const{
        if(n<1.e-3)return;
        float centered=g-p*b/(n+10.f);
        f[0]=centered/(h+.25f);
        f[1]=centered/(h+3.f);
        f[2]=centered/std::sqrt(h+1.f);
        f[3]=(r-s*b/(n+10.f))/std::sqrt(n+50.f);
        f[4]=g/(h+1.f);
        f[5]=b/(n+50.f);
        f[6]=e/std::sqrt(n+20.f);
        f[7]=std::log1p(h);
    }
};
}
extern "C" void hazard(int n,int na,const int *time,const int64_t *p,const int *ids,const int *order,
        const int *next,const int *risk,const float *neural,const int64_t *dest,float *out){
    std::vector<State> table(size_t(na)*H);
    std::vector<Bin> ref(H*1024),global(H);
    std::vector<float> pref;
    int low[H]={};
    for(int first=0,end;first<n;first=end){
        int now=time[order[first]];
        for(end=first+1;end<n && time[order[end]]==now;++end){}
        if(now/86400<=11)continue;
        for(int k=0;k<H;++k){
            int &from=low[k];
            while(from<first && time[order[from]]+window[k]<now){
                int stop=from+1,t=time[order[from]];
                while(stop<first && time[order[stop]]==t)++stop;
                if(t/86400<=11){from=stop;continue;}
                // Predict all tied pages from the same prefix of outcomes.
                for(int pass=0;pass<2;++pass)for(int i=from;i<stop;++i){
                    int row=order[i],w=p[row+1]-p[row];
                    if(w<=2 || risk[row]<0)continue;
                    bool hit=next[row]>=0 && time[next[row]]<=t+window[k];
                    Bin& bucket=ref[k*1024+risk[row]];
                    if(pass){bucket.add(hit);global[k].add(hit);continue;}
                    float base=(global[k].y+1)/(global[k].n+15.);
                    float expct=(bucket.y+30*base)/(bucket.n+30.);
                    float delta=float(hit)-expct,mean=1.f/w;
                    float top=-1.e10f;
                    for(auto j=p[row];j<p[row+1];++j)top=std::max(top,neural[j]);
                    pref.resize(w);
                    float sum=0;
                    for(int j=0;j<w;++j){
                        pref[j]=std::exp(.85f*(neural[p[row]+j]-top));
                        sum+=pref[j];
                    }
                    for(int j=0;j<w;++j){
                        auto pos=p[row]+j;
                        State &s=table[H*ids[pos]+k];
                        s.age(t+window[k]);
                        float prior=pref[j]/sum;
                        float rank=std::clamp(std::log(std::max(1.e-8f,prior*w)),-3.f,3.f);
                        s.add(delta,prior,mean,expct*(1-expct),rank);
                    }
                }
                from=stop;
            }
        }
        for(int i=first;i<end;++i){
            int r=order[i];
            if(dest[r]<0)continue;
            for(auto j=p[r];j<p[r+1];++j){
                float* f=out+32*(dest[r]+j-p[r]);
                for(int k=0;k<H;++k){
                    State s=table[H*ids[j]+k];
                    s.age(now);
                    s.emit(f+8*k);
                }
            }
        }
    }
}
