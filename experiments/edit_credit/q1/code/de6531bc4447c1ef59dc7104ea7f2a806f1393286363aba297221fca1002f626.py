import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, Out,
                      B, H, W,
                      NORM_P,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    x_ptrs = X + pid * (H * W) + offs_m[:, None] * W + offs_n[None, :]
    mask = (offs_m[:, None] < H) & (offs_n[None, :] < W)

    val = tl.load(x_ptrs, mask=mask, other=0.0)

    # triu(diagonal=0): keep upper triangle of the last 2D matrix (H x W)
    triu_mask = offs_n[None, :] >= offs_m[:, None]
    val = tl.where(triu_mask, val, 0.0)

    if NORM_P == 2:
        s = tl.sum(val * val)
        res = tl.sqrt(s)
    elif NORM_P == 1:
        res = tl.sum(tl.abs(val))
    elif NORM_P == 0:
        # count of non-zero
        res = tl.sum((val != 0).to(tl.float32))
    else:
        # general p
        p = NORM_P.to(tl.float32)
        res = tl.sum(tl.abs(val) ** p)
        res = res ** (1.0 / p)

    out_ptr = Out + pid
    tl.store(out_ptr, res.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_M = triton.next_power_of_2(H)
        BLOCK_N = triton.next_power_of_2(W)
        _triu_norm_kernel[(B,)](
            x, out, B, H, W,
            self.norm_p,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
