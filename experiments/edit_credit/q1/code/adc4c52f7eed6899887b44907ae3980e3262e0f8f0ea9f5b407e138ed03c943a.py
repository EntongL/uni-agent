import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(X_ptr, WT_ptr, B_ptr, OUT_ptr,
                            M, N, K,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # fused  Linear( clip( x, 0, 1 ) )   :   OUT[m,n] = sum_k clip(x[m,k],0,1)*Wt[k,n] + bias[n]
    #   X  : (M, K) fp32  row-major, contiguous
    #   Wt : (K, N) fp32  row-major  (== nn.Linear.weight.T.contiguous())
    #   B  : (N,)   fp32
    #   OUT: (M, N) fp32  row-major
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = WT_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(K // BK):
        a = tl.load(x_ptrs)
        a = tl.maximum(tl.minimum(a, 1.0), 0.0)   # clip(x,0,1) at load
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK * N

    bias = tl.load(B_ptr + offs_n)
    acc += bias[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # nn.Linear keeps weight/bias as Parameters.  nn.Module.__getattr__
        # dispatches nn.Parameter instances to __getattr__ (not vars), so
        # self.linear / self.weight / self.bias never shadow the inherited
        # nn.Module.to / npu / device / __call__ / train / eval methods.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features
        x = x.contiguous()
        wT = self.linear.weight.T.contiguous()   # (K, N) row-major
        B = self.linear.bias.contiguous()        # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear_kernel[grid](x, wT, B, out, M, N, K,
                                      BM=BM, BN=BN, BK=BK)
        return out
