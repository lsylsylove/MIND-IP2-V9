// Reconstruct one reader's previous public slate. No query or future labels are used.
// The current display can inform this reader's prior-visit estimate, never another
// query's statistics. All ties and ambiguous preceding visits are excluded.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
namespace {
constexpr int D=128;
double dot(const float *x,const float *y){
    float s=0;
    for(int j=0;j<D;++j)s+=x[j]*y[j];
    return s;
}
}
extern "C" void session(int n,int count,const int* time,const int64_t *p,const int *c,
        const int* prior,const int* prev,const int64_t *off,const float *prob,
        const float *z,const float *v,const int* meta,const int *rows,const int64_t *outptr,float *out){
    #pragma omp parallel num_threads(16)
    {
        std::vector<int> mark(count,-1),last(count,-1),index(count),older(count,-1);
        std::vector<double> post,base;
        #pragma omp for schedule(dynamic,512)
        for(int i=0;i<n;++i){
            int r=rows[i],a=prior[r];
            if(a<0)continue;
            int gap=time[r]-time[a],m=p[a+1]-p[a],w=p[r+1]-p[r];
            double decay=1800./(1800.+gap);
            for(auto j=p[r];j<p[r+1];++j)mark[c[j]]=r;
            int old=prior[a],k=0;
            for(;old>=0 && k<5 && time[r]-time[old]<=86400;old=prior[old],++k)
                for(auto j=p[old];j<p[old+1];++j)older[c[j]]=r;
            double mu=0,top=-1e9,peak=-1e9;
            int kept=0,hit=-1;
            bool observed=prev[r]==a;
            for(auto j=p[a];j<p[a+1];++j) {
                int id=c[j];last[id]=r;index[id]=j-p[a];
                kept+=mark[id]==r;mu+=z[j];top=std::max(top,double(z[j]));
            }
            mu/=m;
            double mass=0,pred=0,conf=0,keep_prior=0,keep_post=0;
            post.resize(m);base.resize(m);
            for(int j=0;j<m;++j){
                auto u=p[a]+j;
                double q=observed ? std::clamp(double(prob[off[r]+j]),.00001,.99999) : 0.5;
                base[j]=std::exp(z[u]-top);
                post[j]=base[j]*(q/(1-q));
                mass+=post[j];pred+=base[j];
                if(post[j]>peak){peak=post[j];hit=j;}
                if(mark[c[u]]==r){keep_post+=post[j];keep_prior+=base[j];}
            }
            conf=peak/mass;
            for(int j=0;j<m;++j){post[j]/=mass;base[j]/=pred;}
            for(auto u=p[r];u<p[r+1];++u) {
                int id=c[u],same=last[id]==r,again=older[id]==r;
                float *f=out+48*(outptr[i]+u-p[r]);
                double c1=0,c2=0,avg=0,exp=0,actual=0,ca=0,cb=0,mx=-1,miss=-1;
                double best=0,post_same_cat=0,post_same_sub=0;
                double other=0,fresh=0;
                for(int j=0;j<m;++j){
                    auto b=c[p[a]+j];
                    if(b==id)continue;
                    double sim=dot(v+int64_t(id)*D,v+int64_t(b)*D);
                    bool cat=meta[2*id]==meta[2*b],sub=meta[2*id+1]==meta[2*b+1];
                    if(j==hit){best=sim;c1=cat;c2=sub;}
                    avg+=sim;mx=std::max(mx,sim);
                    if(mark[b]!=r){miss=std::max(miss,sim);fresh+=sim;}
                    else other+=sim;
                    exp+=base[j]*sim;actual+=post[j]*sim;
                    ca+=base[j]*cat;cb+=base[j]*sub;
                    post_same_cat+=post[j]*cat;post_same_sub+=post[j]*sub;
                }
                int j=index[id];double s=0,b=0,h=0,margin=0;
                if(same){
                    s=z[p[a]+j]-mu;b=base[j];h=post[j];margin=z[p[a]+j]-top;
                }
                f[0]=same; f[1]=again; f[2]=same*again; f[3]=same*decay;
                f[4]=s;f[5]=margin;f[6]=b;f[7]=h;f[8]=h-b;
                f[9]=same*(j==hit); f[10]=s*decay;f[11]=same*std::log1p(gap);
                f[12]=actual;f[13]=exp;f[14]=actual-exp;f[15]=best*conf;
                f[16]=post_same_cat;f[17]=post_same_sub;f[18]=post_same_cat-ca;f[19]=post_same_sub-cb;
                f[20]=c1*conf;f[21]=c2*conf;f[22]=mx;f[23]=std::max(0.,miss);
                f[24]=avg/std::max(1,m-same);f[25]=fresh/std::max(1,m-kept);
                f[26]=other/std::max(1,kept-same); f[27]=actual*decay;
                f[28]=std::log1p(gap);f[29]=std::log(m);f[30]=std::log(w);f[31]=decay;
                f[32]=double(kept)/m;f[33]=double(kept)/w;f[34]=std::log1p(w-kept);
                f[35]=std::log1p(m-kept);f[36]=conf;f[37]=keep_prior/pred;f[38]=keep_post/mass;
                f[39]=observed;f[40]=std::log1p(k);f[41]=1;
                f[42]=same*double(kept)/m;f[43]=same*double(kept)/w;
                f[44]=same*conf;f[45]=same*keep_post/mass;
                f[46]=same*std::log1p(w-kept);f[47]=same*std::log1p(m-kept);
            }
        }
    }
}
