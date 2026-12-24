import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_sig_glu_kernel(X_ptr, OUT_ptr,
                          M, N_half,
                          BM: tl.constexpr, BN: tl.constexpr):
    """
    Fused sigmoid + GLU kernel.
    Input X: shape (M, 2*N_half), contiguous.
    Output: shape (M, N_half), contiguous.

    Computation:
      s = sigmoid(X)          # element-wise
      OUT[m, n] = s[m, n] * sigmoid(s[m, n + N_half])
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    # 2D masks for boundary safety
    mask = (rm[:, None] < M) & (rn[None, :] < N_half)

    # X row stride is 2*N_half
    row_off = rm * (2 * N_half)
    col1 = rn
    col2 = rn + N_half

    x1 = tl.load(X_ptr + row_off[:, None] + col1[None, :], mask=mask, other=0.)
    x2 = tl.load(X_ptr + row_off[:, None] + col2[None, :], mask=mask, other=0.)

    # Element-wise sigmoid on both halves
    e1 = tl.exp(-x1)
    sig1 = 1.0 / (1.0 + e1)
    e2 = tl.exp(-x2)
    sig2 = 1.0 / (1.0 + e2)

    # GLU: sig1 * sigmoid(sig2)
    e2b = tl.exp(-sig2)
    sig_sig2 = 1.0 / (1.0 + e2b)
    res = sig1 * sig_sig2

    out_off = rm * N_half
    tl.store(OUT_ptr + out_off[:, None] + rn[None, :], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        N_half = N // 2
        OUT = torch.empty(M, N_half, device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N_half, BN))

        _fused_sig_glu_kernel[grid](x, OUT, M, N_half, BM=BM, BN=BN)
        return OUT
