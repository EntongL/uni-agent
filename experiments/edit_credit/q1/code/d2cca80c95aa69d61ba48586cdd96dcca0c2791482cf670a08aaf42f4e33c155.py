import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_1d(X, BIAS, OUT,
                     total_elems, N_HALF, HW,
                     BLOCK_SIZE: tl.constexpr):
    """
    X has shape (M, 2*N_HALF, H, W) contiguous.
    For output element at flat index i in (M, N_HALF, H, W):
      m = i // (N_HALF * HW)
      rem = i % (N_HALF * HW)
      n = rem // HW
      hw = rem % HW
    x1 = X[m, n, hw]       -> flat: m*(2*N_HALF*HW) + n*HW + hw
    x2 = X[m, n+N_HALF, hw] -> flat: m*(2*N_HALF*HW) + (n+N_HALF)*HW + hw
    out[i] = abs(x1 * sigmoid(x2)) + BIAS[n]
    BIAS has shape (N_HALF, 1, 1) contiguous, so BIAS[n,0,0] is at flat index n.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems

    # Decompose linear index
    nHW = N_HALF * HW
    m = offs // nHW
    rem = offs % nHW
    n = rem // HW
    hw = rem % HW

    # Compute input offsets
    x1_flat = m * (2 * N_HALF * HW) + n * HW + hw
    x2_flat = x1_flat + N_HALF * HW

    x1 = tl.load(X + x1_flat, mask=mask)
    x2 = tl.load(X + x2_flat, mask=mask)

    glu_out = tl.abs(x1 * tl.sigmoid(x2))

    # Load bias: BIAS[n] where BIAS is contiguous (N_HALF, 1, 1) -> flat index n
    bias_val = tl.load(BIAS + n, mask=mask)

    result = glu_out + bias_val

    tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.n_half = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, N, H, W = x.shape
        N_HALF = self.n_half
        HW = H * W
        total_elems = M * N_HALF * HW
        x_contig = x.contiguous()
        out = torch.empty((M, N_HALF, H, W), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _glu_abs_bias_1d[grid](x_contig, self.bias, out,
                               total_elems, N_HALF, HW,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
