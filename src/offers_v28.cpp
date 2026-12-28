// Compress earlier labeled lists without using their raw candidate order as a signal.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <utility>
#include <vector>
extern "C" void offers(int n, const int64_t* p, const int *items, const int8_t* click,
    const float* z, const int* rows, int *chosen, float *mass) {
    #pragma omp parallel for schedule(dynamic,1024)
    for (int i=0;i<n;++i) {
        using Key = std::pair<float,int>;
        std::vector<Key> a,b;
        int r=rows[i];
        float peak=-1.e9f;
        for (auto j=p[r];j<p[r+1];++j) {
            if(click[j]) a.emplace_back(z[j],items[j]);
            else b.emplace_back(-z[j],items[j]);
            peak=std::max(peak,z[j]);
        }
        double norm=0.;
        for(auto j=p[r];j<p[r+1];++j) norm+=std::exp(double(z[j]-peak));
        // Save surprising clicks and the most plausible missed alternatives.
        int u=std::min(3,int(a.size())),v=std::min(4,int(b.size()));
        std::partial_sort(a.begin(),a.begin()+u,a.end());
        std::partial_sort(b.begin(),b.begin()+v,b.end());
        for(int k=0;k<u;++k) {
            chosen[7*i+k]=a[k].second;
            mass[7*i+k]=std::exp(a[k].first-peak)/norm;
        }
        for(int k=0;k<v;++k) {
            chosen[7*i+3+k]=b[k].second;
            mass[7*i+3+k]=std::exp(-b[k].first-peak)/norm;
        }
    }
}
