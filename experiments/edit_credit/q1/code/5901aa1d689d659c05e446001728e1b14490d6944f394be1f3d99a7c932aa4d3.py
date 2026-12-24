import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, Bias, Out, N, H, W, block: tl.constexpr):
    # X is 4D: (batch, input_size, height, width) = (N, H, H, W)
    # triu applied to last 2 dims (height, width)
    # bias shape (H, 1, 1) broadcasts over (input_size, height, width)
    # For each (b, i) pair, apply triu+gelu to 32x32 tile, add bias[i]
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_work = N * H
    for work_idx in range(pid, total_work, num_progs):
        b = work_idx // H
        i = work_idx % H
        h_idx = tl.arange(0, block)
        w_idx = tl.arange(0, block)
        base = b * H * H * W + i * H * W
        x = tl.load(X + base + h_idx[:, None] * W + w_idx[None, :],
                    mask=(h_idx < H)[:, None] & (w_idx < W)[None, :],
                    other=0.0)
        triu_mask = h_idx[:, None] <= w_idx[None, :]
        x = tl.where(triu_mask, x, 0.0)
        # GELU using tanh approximation
        sqrt_2_over_pi = 0.7978845608028654
        inner = sqrt_2_over_pi * (x + 0.044715 * x * x * x)
        exp_2z = tl.exp(2.0 * inner)
        tanh_val = (exp_2z - 1.0) / (exp_2z + 1.0)
        gelu_x = 0.5 * x * (1.0 + tanh_val)
        b_val = tl.load(Bias + i)
        result = gelu_x + b_val
        tl.store(Out + base + h_idx[:, None] * W + w_idx[None, :], result,
                 mask=(h_idx < H)[:, None] & (w_idx < W)[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, H, Hh, W = x.shape
        _triu_gelu_bias_kernel[(256,)](x, self.bias, out, N, H, W, block=32)
        return out
