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

    # z[m, n] = sum_k x[m, k] * w[n, k] + b[n]   (reference F.linear)
    #
    # Computed as an elementwise float64 K-reduction (NOT tl.dot, which the
    # backend rejects for fp64 and whose fp32 accumulation runs ~0.01 high vs
    # golden's higher-precision F.linear, flipping hardshrink's |e|=0.5 step
    # boundary on elements near the threshold).  fp64 accumulation keeps z
    # close enough to golden that hardshrink agrees; the residual ELU/hardshrink
    # is then the exact reference formula.
    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for _ in range(0, K, BK):
        xv = tl.load(x_ptrs).to(tl.float64)              # (BM, BK)
        wv = tl.load(w_ptrs).to(tl.float64)              # (BN, BK)
        acc += tl.sum(xv[:, :, None] * wv[None, :, :], axis=1)  # (BM, BN)
        x_ptrs += BK * sxk
        w_ptrs += BK * swk

    b = tl.load(B_ptr + offs_n).to(tl.float64)           # (BN,)
    z = acc + b[None, :]                                 # (BM, BN) fp64

    # ELU (float64, downcast to the output element type)
    e = tl.where(z < 0, tl.exp(z), z)

    # hardshrink (lambda = 0.5), STRICT  |e| > 0.5
    y = tl.where(tl.abs(e) > 0.5, e, 0.0)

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

        BM = 16
        BN = 16
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_hardshrink_kernel[grid](
            xc, w, b, y,
            M, N, K,
            xc.stride(0), xc.stride(1),
            w.stride(0), w.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return y.reshape(*orig_shape[:-1], N)
