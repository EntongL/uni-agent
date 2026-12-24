import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_scalar(X, OUT, N, M, n0, i0, i1):
    # one program per reduced column; rank-0 scalar loads only (no vector mask)
    # s1,s2 kept fp32; element-wise x*x in ref element type then fp32-summed
    s1 = 0.0
    s2 = 0.0
    for i in range(i0, i1):
        x = tl.load(X + i * M + n0)
        s1 += x
        s2 += x * x
    nn_ = tl.cast(M, tl.float32)
    mean = s1 / nn_
    var = (s2 - nn_ * mean * mean) / (nn_ - 1.0)
    sd = tl.sqrt(tl.maximum(var, 0.0))
    tl.store(OUT + n0, tl.sin(sd))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        od = x.dim()
        shp = x.shape
        d = (self.dim + od) % od
        # canonicalize to contiguous [R, K, L]: reduced axis at 0, row-major after
        if d == 0:
            A = x.contiguous()
            R = shp[0]
            K = 1
            L = 1
            for j in range(1, od):
                L *= shp[j]
        elif d == od - 1:
            A = x.contiguous()
            R = shp[d]
            K = 1
            for j in range(0, od - 1):
                K *= shp[j]
            L = 1
        else:
            A = x.contiguous()
            K = 1
            for j in range(0, d):
                K *= shp[j]
            L = 1
            for j in range(d + 1, od):
                L *= shp[j]
            R = shp[d]
            A = A.reshape(K, R, L)
            A = A.permute(1, 0, 2).contiguous()
            K2 = A.shape[1]
            L2 = A.shape[2]
            A = A.reshape(R, K2 * L2)
            K = K2 * L2
            L = L2
        R = int(A.shape[0])
        N = int(A.shape[1])
        A = A.contiguous()
        # launch one program per reduced column; each sums column over R rows
        out_flat = torch.empty((N,), device=A.device, dtype=A.dtype)
        grid = (N,)
        _std_sin_scalar[grid](A, out_flat, N, R, 0, 0, R)
        out_shape = [shp[j] for j in range(od) if j != d]
        res = out_flat.view(out_shape)
        return res.to(x.dtype)
