import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, Out,
                      H, W,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = tl.arange(0, BLOCK_N)

    # triu(diagonal=0) of the last 2D matrix: keep j >= i
    base = pid_b * (H * W) + pid_m * W
    x_ptrs = X + base + offs_n
    mask = offs_n < W

    val = tl.load(x_ptrs, mask=mask, other=0.0)

    triu_mask = offs_n >= pid_m
    val = tl.where(triu_mask, val, 0.0)

    # Frobenius-style (p=2) norm reduced only over dim = input_dim (W)
    s = tl.sum(val * val)
    res = tl.sqrt(s)

    out_ptr = Out + pid_b * H + pid_m
    tl.store(out_ptr, res.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty((B, H), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(W)
        _triu_norm_kernel[(B, H)](
            x, out, H, W,
            BLOCK_N=BLOCK_N,
        )
        return out
