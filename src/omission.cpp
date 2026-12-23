// Estimate article omissions in earlier near-repeat visits. For each item,
// hold it out of the page similarity so missing items have the same support.
// Counts at a given second are committed only after all queries at that second.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Mass {
    double lost=0, support=0, background=0;
    void add(float w, float missing, float others) {
        lost += w*missing;
        support += w;
        background += w*others;
    }
    void query(float* out) const {
        out[0]=std::log1p(lost)/3;
        out[1]=std::log((lost+1.5)/(background+1.5));
        out[2]=std::log((lost+1.5)/(support+15)*10);
    }
};
struct State {
    Mass near,strict,loose,late,short_list;
    int displays=0;
    void query(float *out) const {
        near.query(out); strict.query(out+3); loose.query(out+6);
        late.query(out+9); short_list.query(out+12);
        out[15]=std::log((strict.lost+1.)/(displays+200.)*200);
    }
};
}
extern "C" void omission(int n,int articles,const int *time,const int *users,
                         const int64_t *p,const int *ids,const int *order,
                         const int *,float *out) {
    std::vector<int> last(1+*std::max_element(users,users+n),-1),mark(articles,-1);
    std::vector<State> state(articles);
    for(int begin=0,end;begin<n;begin=end) {
        int t=time[order[begin]];
        for(end=begin+1;end<n && time[order[end]]==t;++end){}
        for(int i=begin;i<end;++i) {
            int r=order[i];
            for(auto j=p[r];j<p[r+1];++j) state[ids[j]].query(out+16*j);
        }
        for(int i=begin;i<end;++i) {
            int r=order[i],prev=last[users[r]];
            for(auto j=p[r];j<p[r+1];++j) {
                mark[ids[j]]=r;
                ++state[ids[j]].displays;
            }
            if(prev<0 || t-time[prev]>5400) continue;
            int old=p[prev+1]-p[prev],gap=t-time[prev],matches=0;
            if(old<2) continue;
            for(auto j=p[prev];j<p[prev+1];++j) matches+=mark[ids[j]]==r;
            if(!matches) continue;
            for(auto j=p[prev];j<p[prev+1];++j) {
                auto &a=state[ids[j]];
                int kept=mark[ids[j]]==r;
                int others=matches-kept;
                float base=float(others)/(old-1);
                int dropped=old-1-others;
                float q=base*base;
                float focus=q/(1.f+dropped);
                float background=(dropped+.75f)/(old+2.f);
                float missing=1-kept;
                if(gap<=1800) {
                    a.near.add(focus,missing,background);
                    a.strict.add(dropped==0,missing,background);
                    a.loose.add(q*q,missing,background);
                    if(old<=15) a.short_list.add(focus,missing,background);
                } else a.late.add(focus,missing,background);
            }
        }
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
