import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum(x_ptr, out_ptr, C, H, W, B,
                BH: tl.constexpr):
    # x: (B, C, H, W) contiguous, dim=2 means max over H
    # out[c, w] = sum_b max_h x[b, c, h, w]
    # grid: (C * W,)
    pid = tl.program_id(0)
    c = pid // W
    w = pid % W

    h = tl.arange(0, BH)
    h_mask = h < H

    # stride for b: C*H*W, for c: H*W, for h: W
    total = tl.zeros([1], dtype=x_ptr.dtype.element_ty)
    for b in range(B):
        ptr = x_ptr + b * C * H * W + c * H * W + h * W + w
        v = tl.load(ptr, mask=h_mask, other=float('-inf'))
        total += tl.max(v, axis=0)

    tl.store(out_ptr + c * W + w, total)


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
        _max_einsum[grid](x, out, C, H, W, B, BH=BH)
        return out
