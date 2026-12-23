// Pair frequencies over prior impressions. Local article indices only compact
// the count tables. A row may read counts from strictly earlier timestamps.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int window = 10000;
constexpr int block = 80000;
struct Count {
    int all=0, short_list=0;
    void add(int width, int sign) {
        all+=sign;
        if(width<=15) short_list+=sign;
    }
};
}

extern "C" void coexposure(int n,int articles,const int *time,const int *,
                          const int64_t *p,const int *ids,const int *order,
                          const int *,float *out) {
    std::vector<int> boundaries{0};
    while(boundaries.back()<n){
        int next=std::min(n,boundaries.back()+block);
        while(next<n && time[order[next]]==time[order[next-1]]) ++next;
        boundaries.push_back(next);
    }
    #pragma omp parallel for schedule(dynamic) num_threads(12)
    for(int z=1;z<(int)boundaries.size();++z){
        int begin=boundaries[z-1],stop=boundaries[z],low=std::max(0,begin-window);
        while(low<begin && low>0 && time[order[low]]==time[order[low-1]]) ++low;
        std::vector<int> index(articles,-1);
        int size=0;
        for(int i=low;i<stop;++i){
            int row=order[i];
            for(auto j=p[row];j<p[row+1];++j) if(index[ids[j]]<0) index[ids[j]]=size++;
        }
        std::vector<Count> table(size_t(size)*size);
        std::vector<int> list;
        auto get=[&](int r){
            list.clear();
            for(auto j=p[r];j<p[r+1];++j) list.push_back(index[ids[j]]);
        };
        auto update=[&](int r,int sign){
            get(r);
            for(int a:list){
                Count *row=table.data()+size_t(a)*size;
                for(int b:list) row[b].add(list.size(),sign);
            }
        };
        for(int i=low;i<begin;++i) update(order[i],1);
        for(int start=begin,end;start<stop;start=end){
            int t=time[order[start]];
            for(end=start+1;end<stop && time[order[end]]==t;++end){}
            while(start-low>window){
                int old=time[order[low]];
                do {update(order[low++],-1);} while(low<start && time[order[low]]==old);
            }
            for(int i=start;i<end;++i){
                int r=order[i]; get(r);
                int w=list.size();
                for(int j=0;j<w;++j){
                    int a=list[j];
                    auto *row=table.data()+size_t(a)*size;
                    int na=row[a].all;
                    double mean=0,rev=0,sq=0,lift=0,absent=0,short_cond=0,short_inv=0,short_frac=0;
                    float maxp=0,maxr=0,maxl=-100,minl=100,maxs=0;
                    for(int k=0;k<w;++k){
                        if(j==k) continue;
                        int b=list[k];
                        const auto &item=table[size_t(b)*size+b];
                        int nb=item.all,nab=row[b].all,s=row[b].short_list;
                        float prob=nab/(nb+8.f),reverse=nab/(na+8.f);
                        float l=std::log((nab+2.f)/(2.f+float(na)*nb/std::max(start-low,1)));
                        float sp=s/(item.short_list+5.f);
                        mean+=prob; rev+=reverse; sq+=prob*prob; lift+=l;
                        absent+=nab==0; short_cond+=sp; short_inv+=s/(row[a].short_list+5.f);
                        short_frac+=s/(nab+3.f);
                        maxp=std::max(maxp,prob); maxr=std::max(maxr,reverse);
                        maxl=std::max(maxl,l); minl=std::min(minl,l); maxs=std::max(maxs,sp);
                    }
                    double m=1./std::max(1,w-1);
                    float *f=out+16*(p[r]+j);
                    f[0]=mean*m*5; f[1]=rev*m*5;
                    f[2]=std::sqrt(std::max(0.,sq*m-mean*mean*m*m))*5;
                    f[3]=maxp*2; f[4]=maxr*2; f[5]=lift*m;
                    f[6]=w>1 ? maxl:0; f[7]=w>1 ? minl:0; f[8]=absent*m;
                    f[9]=short_cond*m*5; f[10]=short_inv*m*5;
                    f[11]=short_frac*m*10; f[12]=maxs*2;
                    f[13]=std::log1p(float(na))/5;
                    f[14]=std::log1p(float(row[a].short_list))/4;
                    f[15]=std::log((1+mean)/(1+rev));
                }
            }
            for(int i=start;i<end;++i) update(order[i],1);
        }
    }
}
