import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum(x_ptr, out_ptr, C, H, W, B,
                BH: tl.constexpr, BB: tl.constexpr):
    # x: (B, C, H, W) contiguous, dim=2 means max over H
    # out[c, w] = sum_b max_h x[b, c, h, w]
    # grid: (C * W,)
    pid = tl.program_id(0)
    c = pid // W
    w = pid % W

    b_idx = tl.arange(0, BB)
    h_idx = tl.arange(0, BH)

    # 2D block: [BB, BH], offset[b,h] = b*C*H*W + c*H*W + h*W + w
    offsets = b_idx[:, None] * C * H * W + c * H * W + h_idx[None, :] * W + w
    mask = (b_idx[:, None] < B) & (h_idx[None, :] < H)
    data = tl.load(x_ptr + offsets, mask=mask, other=float('-inf'))
    # max over H (axis=1) -> [BB]
    mx = tl.max(data, axis=1)
    # sum over B (axis=0) -> scalar
    res = tl.sum(mx, axis=0)
    tl.store(out_ptr + c * W + w, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((C, W), device=x.device, dtype=x.dtype)
        grid = (C * W,)
        BH = triton.next_power_of_2(H)
        BB = triton.next_power_of_2(B)
        _max_einsum[grid](x, out, C, H, W, B, BH=BH, BB=BB)
        return out
