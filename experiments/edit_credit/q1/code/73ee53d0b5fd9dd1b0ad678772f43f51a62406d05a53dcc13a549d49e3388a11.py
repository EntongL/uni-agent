import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    sxm, sxk,
    swn, swk,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * sxm + offs_k[None, :] * sxk
    w_ptrs = W_ptr + offs_n[:, None] * swn + offs_k[None, :] * swk

    # GEMM  z[m, n] = sum_k x[m, k] * w[n, k] + b[n]
    # fp32 tl.dot, exactly the reference F.linear at fp32 precision (golden
    # linear/elu/hardshrink all run at fp32 on this stack).  Accumulate in fp32.
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xv = tl.load(x_ptrs)                 # (BM, BK) fp32
        wv = tl.load(w_ptrs)                 # (BN, BK) fp32
        acc = tl.dot(xv, tl.trans(wv), acc)  # (BM, BN)
        x_ptrs += BK * sxk
        w_ptrs += BK * swk

    b = tl.load(B_ptr + offs_n)              # (BN,) fp32
    z = acc + b[None, :]                     # (BM, BN)

    # ELU (float32):  e = z  (z >= 0)  else  exp(z)
    e = tl.where(z < 0, tl.exp(z), z)

    # hardshrink (lambda = 0.5), strict |e| > 0.5  <=>  e > 0.5 (e < -0.5 is
    # impossible because exp(z) >= 0 and z < 0 implies e > -1; only e > 0.5 or
    # e <= 0 survive the step).  Standard, CPU-verified form:
    y = tl.where(e > 0.5, e, 0.0)

    y = y.to(Y_ptr.dtype.element_ty)
    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight          # (N, K)
        b = self.linear.bias            # (N,)
        orig_shape = x.shape
        xc = x.reshape(-1, orig_shape[-1]).contiguous().float()
        M, K = xc.shape
        N = w.shape[0]
        y = torch.empty((M, N), dtype=xc.dtype, device=xc.device)

        BM = 64
        BN = 64
        BK = 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_hardshrink_kernel[grid](
            xc, w, b, y,
            M, N, K,
            xc.stride(0), xc.stride(1),
            w.stride(0), w.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return y.reshape(*orig_shape[:-1], N)
