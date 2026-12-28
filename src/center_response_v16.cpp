// Remove each article's earlier average correction in this day and width cohort.
#include <cstdint>
#include <vector>
#include <array>
namespace {
struct Bin {
    double sums[4]={}; int count=0;
    void add(const float *x){++count; for(int i=0;i<4;++i)sums[i]+=x[i];}
};
}
extern "C" void center(int n,int na,const int *order,const int *time,const int64_t* p,
                        const int *c,const float* raw,float* out){
    std::vector<std::array<Bin,4>> table(na);
    for(int begin=0,end;begin<n;begin=end){
        int t=time[order[begin]];
        for(end=begin+1;end<n && time[order[end]]==t;++end){}
        for(int pass=0;pass<2;++pass)for(int i=begin;i<end;++i){
            int r=order[i],w=p[r+1]-p[r];
            if(w<=2)continue;
            int b=1+(w>10)+(w>40);
            for(auto j=p[r];j<p[r+1];++j){
                auto &all=table[c[j]][0],&bin=table[c[j]][b];
                const float *x=raw+4*j;
                if(pass){all.add(x);bin.add(x);continue;}
                for(int k=0;k<4;++k){
                    double mean=all.sums[k]/(all.count+25.);
                    out[8*j+k]=x[k]-mean;
                    out[8*j+k+4]=x[k]-(bin.sums[k]+25.*mean)/(bin.count+25.);
                }
            }
        }
    }
}
