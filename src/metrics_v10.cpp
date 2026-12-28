#include <cmath>
#include <cstdint>
#include <algorithm>
extern "C" void metrics(int n,const int64_t* p,const int8_t* y,const float* z,double* result){
    double inv[11]={},ideal[11]={};
    for(int i=1;i<=10;++i){inv[i]=1./std::log2(i+1.);ideal[i]=ideal[i-1]+inv[i];}
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i){
        const auto lo=p[i],end=p[i+1];
        int count=0,total=0;
        double rr=0,d5=0,d10=0;
        for(auto j=lo;j<end;++j){
            if(!y[j])continue;
            int r=1;
            for(auto k=lo;k<end;++k)r+=(z[k]>z[j])||(z[k]==z[j] && k<j);
            ++count;total+=r;rr+=1./r;
            if(r<=5)d5+=inv[r];
            if(r<=10)d10+=inv[r];
        }
        double* u=result+4*i;
        u[0]=1.-double(total-count*(count+1)/2)/(count*(end-lo-count));
        u[1]=rr/count;u[2]=d5/ideal[std::min(count,5)];u[3]=d10/ideal[std::min(count,10)];
    }
}
