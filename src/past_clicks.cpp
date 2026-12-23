// Previous training pages are grouped by reader before scoring a later day.
#include <cmath>
#include <cstdint>
#include <algorithm>
extern "C" void past_clicks(int n, const int64_t* start, const int* ids, const int* users,
    const int64_t* past, const int* shown, const float* coefficients, const int* tags,
    const float* vec,float* output){
    constexpr int D=128;
    #pragma omp parallel for schedule(dynamic,256)
    for(int i=0;i<n;++i){
        int u=users[i];
        auto a=past[u],b=past[u+1];
        if(a==b)continue;
        float mean[D]={},residual[D]={},nclick=0;
        for(auto k=a;k<b;++k){
            const float* q=vec+D*shown[k];
            float w=coefficients[k],p=w>0?1.f:0.f;
            for(int j=0;j<D;++j){mean[j]+=q[j]*p;residual[j]+=q[j]*w;}
            nclick+=p;
        }
        float scale=1/std::sqrt(2.f+nclick);
        for(auto k=start[i];k<start[i+1];++k){
            int x=ids[k];
            const float* q=vec+D*x;
            float pos=0,rel=0,cat=0,sub=0,exact=0,peak=-1,catpos=0,subpos=0,neg=0;
            for(int j=0;j<D;++j){pos+=mean[j]*q[j];rel+=residual[j]*q[j];}
            for(auto r=a;r<b;++r){
                int h=shown[r];
                float w=coefficients[r];
                if(x==h){
                    if(w>0){exact+=1;pos-=1;}
                    else neg+=1;
                    rel-=w;
                    continue;
                }
                bool same=tags[x*2]==tags[h*2],detail=tags[x*2+1]==tags[h*2+1];
                cat+=w*same;sub+=w*detail;
                if(w>0){
                    catpos+=same;subpos+=detail;
                    float dot=0;
                    for(int j=0;j<D;++j)dot+=q[j]*vec[D*h+j];
                    peak=std::max(peak,dot);
                }
            }
            auto o=output+9*k;
            o[0]=pos*scale;o[1]=rel*scale;o[2]=cat*scale;o[3]=sub*scale;
            o[4]=catpos*scale;o[5]=subpos*scale;o[6]=std::max(0.f,peak);
            o[7]=std::min(1.f,exact);o[8]=std::log1p(neg);
        }
    }
}
