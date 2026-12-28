// Each query sees only already-completed returns by different readers.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>
namespace {
struct State{
    int last=0;
    double h[12]{};
    void advance(int time) {
        if(last && time>last) {
            double f=std::exp((last-time)/10800.);
            for(double &v:h)v*=f;
        }
        last=time;
    }
    void add(const float *x) {
        double delta=x[1]-x[0], c=x[2];
        h[0]+=1; h[1]+=x[0]; h[2]+=x[1]; h[3]+=delta*delta;
        h[4]+=delta*c; h[5]+=c*x[0]; h[6]+=delta*x[3]; h[7]+=x[3]*x[0];
        h[8]+=x[4]; h[9]+=x[5]; h[10]+=x[6]; h[11]+=x[7];
    }
    void write(float* out,const State* own)const{
        double a[12];
        for(int k=0;k<12;++k)a[k]=h[k]-(own?own->h[k]:0);
        double n=a[0],v=a[1],m=a[2],d=m-v;
        if(n<1.e-7)return;
        out[0]=std::log1p(n);out[1]=std::log1p(v);out[2]=std::log1p(m);
        out[3]=d/std::sqrt(1.+v);out[4]=d/std::sqrt(.04+std::max(0.,a[3]));
        out[5]=std::log((.25+m)/(.25+v));out[6]=d/(.1+v);
        out[7]=a[4]/std::sqrt(.1+a[5]);out[8]=a[6]/std::sqrt(.1+a[7]);
        out[9]=a[8]/std::sqrt(1.+v);out[10]=a[9]/std::sqrt(1.+v);
        out[11]=a[10]/std::sqrt(1.+v);out[12]=a[11]/std::sqrt(1.+v);
        out[13]=std::log1p(std::max(0.,a[3]));
        out[14]=m/(1.+n);out[15]=d/std::sqrt(1.+n);
    }
};
}
extern "C" void late_return(int count,int ne,int nq,const int* event_order,const int* times,
        const int* reader,const int* article,const float* values,const int* order,const int* query_times,
        const int* query_users,const int64_t* p,const int* cand,int part,float* out){
    std::vector<std::vector<int>> events(count);
    for(int i=0;i<ne;++i){
        int j=event_order[i];events[article[j]].push_back(j);
    }
    struct Query { int row; int dest; };
    std::vector<std::vector<Query>> queries(count);
    for(int j=0;j<nq;++j){
        int r=order[j];
        for(int64_t a=p[r];a<p[r+1];++a)
            if(!events[cand[a]].empty())queries[cand[a]].push_back({r,int(a)});
    }
    #pragma omp parallel for schedule(dynamic,4)
    for(int id=0;id<count;++id){
        if(queries[id].empty())continue;
        auto &visits=events[id];
        std::unordered_map<int,State> own;
        State total;
        size_t left=0;
        for(auto q:queries[id]){
            int t=query_times[q.row],u=query_users[q.row];
            while(left<visits.size() && times[visits[left]]<t){
                int e=visits[left++];
                State &me=own[reader[e]];
                total.advance(times[e]); me.advance(times[e]);
                total.add(values+8*e); me.add(values+8*e);
            }
            if(!left)continue;
            State copy=total;copy.advance(t);
            auto it=own.find(u);
            State mine;
            if(it!=own.end()){mine=it->second;mine.advance(t);}
            copy.write(out+32LL*q.dest+16*part,it==own.end()?nullptr:&mine);
        }
    }
}
