// At revisit time, estimate the counterfactual availability of every item from
// the preceding page using contemporaneous pages from *other* readers.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
constexpr int window=2048, block=64000;
struct Mass {
    double sum=0,high=0,small=0;
    void add(double sim,int width,int query){
        double w=sim*sim;
        sum+=w;
        high+=w*w;
        if(width<=query) small+=w;
    }
};
}
extern "C" void transitions(int n,int articles,const int *time,const int *users,
                             const int64_t *p,const int *ids,const int *order,
                             const int *prev,const int64_t *off,float *out) {
    std::vector<int> bounds{0};
    while(bounds.back()<n) {
        int r=std::min(n,bounds.back()+block);
        while(r<n && time[order[r]]==time[order[r-1]]) ++r;
        bounds.push_back(r);
    }
    #pragma omp parallel for schedule(dynamic) num_threads(12)
    for(int z=1;z<(int)bounds.size();++z){
        int start=bounds[z-1],stop=bounds[z],lo=std::max(0,start-window);
        while(lo>0 && lo<start && time[order[lo]]==time[order[lo-1]]) ++lo;
        int base=lo;
        std::vector<std::vector<int>> index(articles);
        std::vector<int> head(articles),mark(articles,-1),width(stop-base);
        std::vector<int> counts(stop-base);
        auto insert=[&](int i) {
            int r=order[i]; width[i-base]=p[r+1]-p[r];
            for(auto j=p[r];j<p[r+1];++j) index[ids[j]].push_back(i-base);
        };
        for(int i=lo;i<start;++i) insert(i);
        for(int begin=start,end;begin<stop;begin=end) {
            int t=time[order[begin]];
            for(end=begin+1;end<stop && time[order[end]]==t;++end){}
            while(begin-lo>window){
                int old=time[order[lo]];
                do {++lo;} while(lo<begin && time[order[lo]]==old);
            }
            for(int i=begin;i<end;++i) {
                int r=order[i],old=prev[r];
                if(old<0) continue;
                int a=p[old+1]-p[old],b=p[r+1]-p[r];
                std::fill(counts.begin()+lo-base,counts.begin()+begin-base,0);
                for(auto j=p[r];j<p[r+1];++j) {
                    int id=ids[j];mark[id]=r;
                    auto &list=index[id];int &k=head[id];
                    while(k<(int)list.size() && list[k]<lo-base) ++k;
                    for(int s=k;s<(int)list.size();++s) ++counts[list[s]];
                }
                int matches=0;
                for(auto j=p[old];j<p[old+1];++j) matches+=(mark[ids[j]]==r);
                Mass total;
                for(int k=lo-base;k<begin-base;++k) {
                    if(users[order[k+base]]==users[r]) {counts[k]=-1;continue;}
                    int m=counts[k];
                    if(m>0) total.add(double(m*m)/(b*width[k]),width[k],b);
                }
                for(auto j=p[old];j<p[old+1];++j) {
                    int id=ids[j],kept=mark[id]==r;
                    auto &list=index[id];int &k=head[id];
                    while(k<(int)list.size() && list[k]<lo-base) ++k;
                    Mass yes,remove;
                    int count=0;
                    for(int u=k;u<(int)list.size();++u) {
                        int h=list[u],m=counts[h];
                        if(m<0) continue;
                        ++count;
                        if(!m) continue;
                        double den=1./(b*width[h]);
                        remove.add(m*m*den,width[h],b);
                        yes.add((m-kept)*(m-kept)*den,width[h],b);
                    }
                    auto rate=[](double x,double all,double remove,double prior){
                        return float(x/(x+std::max(0.,all-remove)+prior));
                    };
                    float *f=out+16*(off[r]+j-p[old]);
                    f[0]=t-time[old]; f[1]=a; f[2]=b; f[3]=kept;
                    f[4]=matches; f[5]=a-matches; f[6]=b-matches;
                    f[7]=float(matches)/a; f[8]=float(matches)/b;
                    f[9]=count;
                    f[10]=rate(yes.sum,total.sum,remove.sum,.25);
                    f[11]=rate(yes.high,total.high,remove.high,.03);
                    f[12]=rate(yes.small,total.small,remove.small,.25);
                    f[13]=yes.sum; f[14]=total.sum; f[15]=total.high;
                }
            }
            for(int i=begin;i<end;++i) insert(i);
        }
    }
}
