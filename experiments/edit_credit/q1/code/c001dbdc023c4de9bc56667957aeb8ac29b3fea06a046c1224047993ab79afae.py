import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(X, W, BIAS, OUT,
                            M, N, K,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X: [M, N, K, K]  (M=batch, N=channel, K=H=height, K=W=width)
    # W: [N]           (per-channel PReLU weight)
    # BIAS: [N, 1, 1]
    # OUT: [M, N, K, K]
    pm = tl.program_id(0)
    pn = tl.program_id(1)

    rows = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pn * BLOCK_N + tl.arange(0, BLOCK_N)

    # base pointer for this (m, n) 2D tile
    x_ptr = X + (pm * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * (N * K * K) \
              + pn * K * K \
              + tl.arange(0, BLOCK_N)[None, :]

    # PReLU weight and bias are per-channel scalars (N=1 here but stay general)
    w = tl.load(W + pn)
    bias = tl.load(BIAS + pn)

    # 2D mask within the KxK tile
    mask_2d = (rows[:, None] < K) & (cols[None, :] < K)
    # lower-triangular mask (torch.tril keeps row >= col)
    tril_mask = (rows[:, None] >= cols[None, :])

    valid = mask_2d & tril_mask

    x = tl.load(x_ptr, mask=valid, other=0.0)
    # PReLU: relu(x) + w * min(0, x)
    y = tl.maximum(x, 0.0) + w * tl.minimum(x, 0.0)
    y = y + bias

    out_ptr = OUT + (pm * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * (N * K * K) \
                + pn * K * K \
                + tl.arange(0, BLOCK_N)[None, :]
    tl.store(out_ptr, y, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.num_parameters = num_parameters
        self.in_channels = in_channels
        self.bias_shape = bias_shape
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, N, H, Wd = x.shape
        out = torch.empty_like(x)
        weight = self.prelu.weight
        bias = self.bias
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(H, BLOCK_M), N)
        _prelu_tril_bias_kernel[grid](
            x, weight, bias, out,
            M, N, Wd,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
