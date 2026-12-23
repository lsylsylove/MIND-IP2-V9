// Exposure lift among earlier readers of the same articles in the supplied history.
// The rolling state never sees click labels and excludes the whole current second.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void overlap(int n,int size,int length,const int *time,const int *order,
                         const int64_t *ptr,const int *ids,const int *hist,float *out) {
    constexpr int window=24000,step=72000;
    std::vector<int> boundaries{0};
    while(boundaries.back()<n) {
        int b=std::min(n,boundaries.back()+step);
        while(b<n && time[order[b]]==time[order[b-1]]) ++b;
        boundaries.push_back(b);
    }
    #pragma omp parallel for schedule(dynamic) num_threads(12)
    for(int z=1;z<int(boundaries.size());++z){
        int start=boundaries[z-1],stop=boundaries[z],low=std::max(0,start-window);
        while(low>0 && low<start && time[order[low]]==time[order[low-1]]) ++low;
        // Compress addresses over this block. Allocation IDs do not enter any feature.
        std::vector<int> aidx(size,-1),hidx(size,-1),last(size,-1);
        std::vector<int> history,off{0};
        int na=0,nh=0,base=low;
        for(int i=base;i<stop;++i){
            int r=order[i];
            for(auto j=ptr[r];j<ptr[r+1];++j) if(aidx[ids[j]]<0) aidx[ids[j]]=na++;
            for(int j=length-1;j>=0;--j){
                int h=hist[int64_t(r)*length+j];
                if(!h || last[h]==r) continue;
                last[h]=r;
                if(hidx[h]<0) hidx[h]=nh++;
                history.push_back(hidx[h]);
            }
            off.push_back(history.size());
        }
        nh=std::max(nh,1);
        std::vector<uint16_t> joint(size_t(na)*nh);
        std::vector<int> counts(na),readers(nh);
        int valid=0;
        auto change=[&](int i,int sign){
            int r=order[i],l=off[i-base],u=off[i-base+1];
            if(l==u) return;
            valid+=sign;
            for(int k=l;k<u;++k) readers[history[k]]+=sign;
            for(auto j=ptr[r];j<ptr[r+1];++j){
                int a=aidx[ids[j]];
                counts[a]+=sign;
                auto *cells=joint.data()+size_t(a)*nh;
                for(int k=l;k<u;++k) cells[history[k]]+=sign;
            }
        };
        for(int i=low;i<start;++i) change(i,1);
        for(int begin=start,end;begin<stop;begin=end){
            int t=time[order[begin]];
            for(end=begin+1;end<stop && time[order[end]]==t;++end){}
            while(begin-low>window){
                int old=time[order[low]];
                do {change(low++,-1);} while(low<begin && time[order[low]]==old);
            }
            for(int i=begin;i<end;++i){
                int r=order[i],l=off[i-base],u=off[i-base+1];
                int num=std::max(1,u-l),nr=std::min(5,num);
                for(auto j=ptr[r];j<ptr[r+1];++j){
                    auto *f=out+16*j;
                    std::fill(f,f+16,0.f);
                    int a=aidx[ids[j]];
                    float prob=counts[a]/float(std::max(1,valid));
                    const auto *cells=joint.data()+size_t(a)*nh;
                    float maximum=0,second=0,hi=0,lo=0,mass=0,expected=0;
                    for(int k=l;k<u;++k){
                        int h=history[k],p=readers[h],v=cells[h];
                        float e=p*prob;
                        float z=(v-e)/std::sqrt(e+1.5f);
                        float d=(v-e)/(e+3.f);
                        float rate=v/(p+4.f);
                        f[0]+=z; f[1]+=d; f[2]+=rate;
                        f[3]+=v>0; f[4]+=d*d;
                        if(z>maximum){second=maximum;maximum=z;}
                        else second=std::max(z,second);
                        hi=std::max(hi,rate); lo=std::min(lo,z);
                        mass+=v; expected+=e;
                        if(k<l+5){f[5]+=z;f[6]+=d;f[7]+=rate;}
                    }
                    f[0]/=num;f[1]/=num;f[2]*=5.f/num;f[3]/=num;
                    f[4]=std::log1p(f[4]/num);
                    f[5]/=nr;f[6]/=nr;f[7]*=5.f/nr;
                    f[8]=std::log1p(maximum);f[9]=std::log1p(second);f[10]=hi*3;
                    f[11]=std::log1p(-lo);f[12]=std::log((mass+5)/(expected+5));
                    f[13]=std::log1p(mass)/5; f[14]=std::log1p(expected)/5;
                    f[15]=std::asinh((mass-expected)/std::sqrt(expected+5));
                }
            }
            for(int i=begin;i<end;++i) change(i,1);
        }
    }
}
