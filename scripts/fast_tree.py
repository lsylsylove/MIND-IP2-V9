"""Exact numeric LightGBM inference for finite float32 features on CUDA."""
import ctypes, os, subprocess, tempfile
from pathlib import Path
import numpy as np
import torch


def pack(model,columns):
    nodes=[]
    leaves=[]
    remap=[columns.index(k) for k in model.feature_name()]
    def visit(node):
        if 'leaf_value' in node:
            leaves.append(node['leaf_value'])
            return -len(leaves)
        if node['decision_type']!='<=' or node['missing_type']!='None':
            raise ValueError('Expected numeric splits without missing values')
        threshold=float(node['threshold'])
        value=np.float32(threshold)
        # Input features are float32, thresholds in the source model are double.
        if value>threshold:
            value=np.nextafter(value,np.float32(-np.inf))
        i=len(nodes)
        nodes.append(None)
        left=visit(node['left_child'])
        right=visit(node['right_child'])
        nodes[i]=(remap[node['split_feature']],value.view(np.int32),left,right)
        return i
    info=model.dump_model()
    if info['num_class']!=1 or info['average_output']:
        raise ValueError('Expected additive scalar tree corrections')
    roots=[visit(t['tree_structure']) for t in info['tree_info']]
    return np.array(nodes,dtype=np.int32),np.array(roots,dtype=np.int32),np.array(leaves,dtype=np.float64)


class TreeScorer:
    def __init__(self,models,columns):
        cap=torch.cuda.get_device_capability()
        nvcc=os.environ.get('IP2_NVCC','/usr/local/cuda-12.9/bin/nvcc')
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(__file__).resolve().parents[1]/'src/tree_score.cu'
            lib=Path(tmp)/'trees.so'
            subprocess.run([nvcc,'-O3','--shared','-Xcompiler','-fPIC',f'-arch=sm_{cap[0]}{cap[1]}',
                            str(src),'-o',str(lib)],check=True)
            self.fn=ctypes.CDLL(str(lib)).tree_score
        self.fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
        self.fn.restype=ctypes.c_int
        self.columns=columns
        self.models=[[torch.from_numpy(z).cuda() for z in pack(model,columns)] for model in models]

    def __call__(self,x):
        if x.ndim!=2 or x.shape[1]!=len(self.columns) or x.dtype!=np.float32 or not np.isfinite(x).all():
            raise ValueError('Mismatched feature matrix')
        features=torch.from_numpy(x).cuda().T.contiguous()
        stream=torch.cuda.current_stream().cuda_stream
        result=[]
        for nodes,roots,leaves in self.models:
            out=torch.empty(len(x),device='cuda',dtype=torch.float32)
            status=self.fn(nodes.data_ptr(),roots.data_ptr(),leaves.data_ptr(),len(roots),
                           features.data_ptr(),len(x),out.data_ptr(),stream)
            if status:
                raise RuntimeError(f'Tree kernel error {status}')
            result.append(out)
        return torch.stack(result).cpu().numpy()
