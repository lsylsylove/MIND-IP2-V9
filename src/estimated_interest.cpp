// Structural probabilities concern the earlier page. Make their aggregates
// available only after the return timestamp and the classifier cutoff.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
namespace {
struct Sum {
    double n=0,mass=0,base=0,sq=0,sharp=0;
    void update(double z,double mean,double weight){
        n+=weight; mass+=z*weight; base+=mean*weight;
        sq+=z*z*weight;
        sharp+=weight*(z>.65);
    }
    void write(float *f) const {
        f[0]=std::log1p(mass);
        f[1]=std::log((mass+.75)/(base+.75));
        f[2]=(mass+.5)/(n+12);
        f[3]=std::log((sq+.4)/(base+.8));
        f[4]=std::log((sharp+.5)/(n+50));
    }
};
struct Stats { Sum all,rapid,confident; int shown=0; };
}
extern "C" void estimated(int n,int articles,int cutoff,const int *time,
                           const int64_t *p,const int *ids,const int *order,
                           const int *prev,const int64_t *off,const float *prob,float *out) {
    std::vector<Stats> table(articles);
    for(int start=0,end;start<n;start=end){
        int t=time[order[start]];
        for(end=start+1;end<n && time[order[end]]==t;++end){}
        if(t/86400<=cutoff) continue;
        for(int i=start;i<end;++i){
            int r=order[i];
            for(auto j=p[r];j<p[r+1];++j){
                auto &a=table[ids[j]];
                float *f=out+16*j;
                a.all.write(f); a.rapid.write(f+5); a.confident.write(f+10);
                f[15]=std::log((a.rapid.sq+.5)/(a.shown+100)*200.);
            }
        }
        for(int i=start;i<end;++i) {
            int r=order[i],old=prev[r];
            for(auto j=p[r];j<p[r+1];++j) ++table[ids[j]].shown;
            if(old<0 || time[old]/86400<=cutoff) continue;
            double mass=0,sq=0;
            for(auto k=off[r];k<off[r+1];++k){
                double v=prob[k];
                mass+=v; sq+=v*v;
            }
            double mean=mass/(off[r+1]-off[r]);
            double confidence=sq/std::max(.001,mass);
            for(auto j=p[old];j<p[old+1];++j){
                auto &a=table[ids[j]];
                double v=prob[off[r]+j-p[old]];
                a.all.update(v,mean,1);
                if(t-time[old]<1800) a.rapid.update(v,mean,1);
                a.confident.update(v,mean,confidence);
            }
        }
    }
}
