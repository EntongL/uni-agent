import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(X, W, BIAS, OUT,
                            N, K,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X:   [M, N, K, K]  (M=batch, N=channel, K=H=height, K=W=width)
    # W:   [N]  per-channel PReLU slope (negative-side gain)
    # BIAS: [N] per-channel bias
    # OUT: [M, N, K, K]
    pm = tl.program_id(0)
    pn = tl.program_id(1)

    rows = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pn * BLOCK_N + tl.arange(0, BLOCK_N)

    base = X + (pm * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * (N * K * K) \
           + pn * K * K \
           + tl.arange(0, BLOCK_N)[None, :]

    # per-channel scalars
    w = tl.load(W + pn)
    b = tl.load(BIAS + pn)

    # lower-triangular mask (torch.tril keeps row >= col)
    mask_2d = (rows[:, None] < K) & (cols[None, :] < K)
    valid = mask_2d & (rows[:, None] >= cols[None, :])

    x = tl.load(base, mask=valid, other=0.0)
    # PReLU: relu(x) + w * min(0, x); then add bias
    y = tl.maximum(x, 0.0) + w * tl.minimum(x, 0.0) + b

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
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(H, BLOCK_M), N)
        _prelu_tril_bias_kernel[grid](
            x,
            self.prelu.weight,
            self.bias.reshape(-1),
            out,
            N, Wd,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
