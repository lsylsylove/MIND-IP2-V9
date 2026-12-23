// Label-free streaming features. Read all rows tied at time t before updating state.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Article {
    int first=0, last=0, n=0, small=0, tiny=0;
    double log_width=0, inv_width=0;
    int windows[5]={};
};

extern "C" void exposure(int n, int articles, const int *times, const int *users,
                         const int64_t *ptr, const int *cand, const int *order,
                         const int *user_order, float *features) {
    constexpr int dim=16;
    const int window[5]={300,1800,7200,21600,86400};
    int low[5]={};
    std::vector<Article> stats(articles);
    for(int begin=0, end; begin<n; begin=end) {
        int t=times[order[begin]];
        for(end=begin+1; end<n && times[order[end]]==t; ++end) {}
        for(int k=0;k<5;++k) {
            while(low[k]<begin && times[order[low[k]]] < t-window[k]) {
                int r=order[low[k]++];
                for(auto j=ptr[r];j<ptr[r+1];++j) --stats[cand[j]].windows[k];
            }
        }
        for(int i=begin;i<end;++i) {
            int r=order[i];
            for(auto j=ptr[r];j<ptr[r+1];++j) {
                float *f=features+dim*j;
                auto &a=stats[cand[j]];
                for(int k=0;k<5;++k) f[k]=std::log1p(float(a.windows[k]))/5;
                f[5]=std::log1p(float(a.n))/6;
                f[6]=a.n ? std::log1p(float(t-a.first))/6 : 0;
                f[7]=a.n ? std::log1p(float(t-a.last))/6 : 2.5f;
                f[8]=(a.log_width+30)/(a.n+10)/3;
                f[9]=(a.inv_width+1)/(a.n+10)*10;
                f[10]=(a.small+5.f)/(a.n+50)*5;
                f[11]=(a.tiny+1.f)/(a.n+50)*20;
                f[12]=std::log((a.windows[0]+3.f)*6/(a.windows[1]+18.f));
                f[13]=std::log((a.windows[1]+5.f)*4/(a.windows[2]+20.f));
            }
        }
        for(int i=begin;i<end;++i) {
            int r=order[i], width=ptr[r+1]-ptr[r];
            float lw=std::log(float(width));
            for(auto j=ptr[r];j<ptr[r+1];++j) {
                auto &a=stats[cand[j]];
                if(!a.n) a.first=t;
                a.last=t; ++a.n; a.small+=width<=15; a.tiny+=width<=5;
                a.log_width+=lw; a.inv_width+=1.f/width;
                for(auto &count:a.windows) ++count;
            }
        }
    }
    std::vector<int> owner(articles,-1), last(articles), count(articles);
    for(int begin=0,end;begin<n;begin=end) {
        int r0=user_order[begin], u=users[r0], t=times[r0];
        for(end=begin+1;end<n && users[user_order[end]]==u && times[user_order[end]]==t;++end) {}
        for(int i=begin;i<end;++i) {
            int r=user_order[i];
            for(auto j=ptr[r];j<ptr[r+1];++j) {
                int id=cand[j];
                features[dim*j+14]=owner[id]==u ? std::log1p(float(count[id])) : 0;
                features[dim*j+15]=owner[id]==u ? std::log1p(float(t-last[id]))/6 : 0;
            }
        }
        for(int i=begin;i<end;++i) {
            int r=user_order[i];
            for(auto j=ptr[r];j<ptr[r+1];++j) {
                int id=cand[j];
                if(owner[id]!=u) count[id]=0;
                owner[id]=u; last[id]=t; ++count[id];
            }
        }
    }
}
