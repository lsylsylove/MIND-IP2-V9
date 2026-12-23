// Statistics from completed page revisits. All inputs are unlabeled.
// For each article estimate its omission from a subsequent page viewed by the
// same reader. Condition on how much of the rest of the first page remained.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Bin {
    float weight=0, retained=0, expected=0;
    void add(float w,float kept,float base) {
        weight+=w;
        retained+=w*kept;
        expected+=w*base;
    }
    void write(float* f) const {
        f[0]=std::log1p(weight)/4;
        f[1]=(retained+.5f*10)/(weight+10);
        f[2]=(retained-expected)/(weight+15)*5;
    }
};
struct Article {
    Bin rapid,normal,strong,shorter,late;
    int displays=0;
    void write(float *f) const {
        rapid.write(f);
        normal.write(f+3);
        strong.write(f+6);
        shorter.write(f+9);
        late.write(f+12);
        f[15]=std::log((strong.weight-strong.retained+3.f)/(displays+100.f)*40.f);
    }
};
}

extern "C" void revisit(int n,int articles,const int *time,const int *users,
                        const int64_t *p,const int *ids,const int *order,
                        const int *,float *out) {
    std::vector<int> last(1+*std::max_element(users,users+n),-1);
    std::vector<int> mark(articles,-1);
    std::vector<Article> stats(articles);
    for(int begin=0,end;begin<n;begin=end) {
        int t=time[order[begin]];
        for(end=begin+1;end<n && time[order[end]]==t;++end){}
        // Read every impression at t before accumulating any transitions ending at t.
        for(int i=begin;i<end;++i) {
            int r=order[i];
            for(auto j=p[r];j<p[r+1];++j) stats[ids[j]].write(out+16*j);
        }
        for(int i=begin;i<end;++i) {
            int r=order[i],prev=last[users[r]];
            for(auto j=p[r];j<p[r+1];++j) {
                mark[ids[j]]=r;
                ++stats[ids[j]].displays;
            }
            if(prev<0 || t-time[prev]>10800) continue;
            int old=p[prev+1]-p[prev],gap=t-time[prev],matches=0;
            if(old<3) continue;
            for(auto j=p[prev];j<p[prev+1];++j) matches+=mark[ids[j]]==r;
            for(auto j=p[prev];j<p[prev+1];++j) {
                auto &a=stats[ids[j]];
                float kept=mark[ids[j]]==r;
                float base=(matches-kept)/(old-1);
                if(gap<=1800) {
                    if(gap<=600) a.rapid.add(1,kept,base);
                    a.normal.add(1,kept,base);
                    a.strong.add(base*base*base,kept,base);
                    if(old<=20) a.shorter.add(1,kept,base);
                } else a.late.add(1,kept,base);
            }
        }
        // A tied previous session is ambiguous, so do not pick an arbitrary page.
        for(int i=begin;i<end;++i){
            int r=order[i],&index=last[users[r]];
            if(index==-2 || (index>=0 && time[index]==t)) index=-2;
            else index=r;
        }
        for(int i=begin;i<end;++i){
            int &index=last[users[order[i]]];
            if(index==-2) index=-1;
        }
    }
}
