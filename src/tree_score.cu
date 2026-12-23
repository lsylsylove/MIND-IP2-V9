#include <cuda_runtime.h>

// Dense array of numeric splits. Negative children index the leaf array.
// Accumulate in the original tree order with double-precision leaves.
__global__ void predict_rows(const int4* nodes,const int* roots,const double* leaves,
                             int ntrees,const float* features,int n,float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    double score=0.;
    for (int j=0;j<ntrees;++j) {
        int k=roots[j];
        while(k>=0) {
            const int4 q=nodes[k];
            float v=features[q.x*n+i];
            k=v<=__int_as_float(q.y) ? q.z:q.w;
        }
        score+=leaves[~k];
    }
    out[i]=float(score);
}
extern "C" int tree_score(const int4* nodes,const int* roots,const double* leaves,
                         int ntrees,const float* features,int n,float* out,cudaStream_t stream) {
    predict_rows<<<(n+127)/128,128,0,stream>>>(nodes,roots,leaves,ntrees,features,n,out);
    return int(cudaGetLastError());
}
