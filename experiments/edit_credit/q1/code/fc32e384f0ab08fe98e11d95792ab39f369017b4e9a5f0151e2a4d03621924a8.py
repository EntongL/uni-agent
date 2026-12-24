import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum(x_ptr, out_ptr, C, H, W, B, dim,
                BH: tl.constexpr, BB: tl.constexpr):
    # x: (B, C, H, W) contiguous
    # dim=2: max over H, out[c,w] = sum_b max_h x[b,c,h,w]
    # dim=3: max over W, out[c,h] = sum_b max_w x[b,c,h,w]
    pid = tl.program_id(0)

    if dim == 2:
        # max over H, output is (C, W)
        c = pid // W
        w = pid % W
        h_idx = tl.arange(0, BH)
        b_idx = tl.arange(0, BB)
        offsets = b_idx[:, None] * C * H * W + c * H * W + h_idx[None, :] * W + w
        mask = (b_idx[:, None] < B) & (h_idx[None, :] < H)
        data = tl.load(x_ptr + offsets, mask=mask, other=float('-inf'))
        mx = tl.max(data, axis=1)
        res = tl.sum(mx, axis=0)
        tl.store(out_ptr + c * W + w, res)
    else:
        # dim=3: max over W, output is (C, H)
        c = pid // H
        h = pid % H
        w_idx = tl.arange(0, BH)  # reuse BH for W since H==W
        b_idx = tl.arange(0, BB)
        offsets = b_idx[:, None] * C * H * W + c * H * W + h * W + w_idx[None, :]
        mask = (b_idx[:, None] < B) & (w_idx[None, :] < W)
        data = tl.load(x_ptr + offsets, mask=mask, other=float('-inf'))
        mx = tl.max(data, axis=1)
        res = tl.sum(mx, axis=0)
        tl.store(out_ptr + c * H + h, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        if self.dim == 2:
            out = torch.empty((C, W), device=x.device, dtype=x.dtype)
            grid = (C * W,)
        else:
            out = torch.empty((C, H), device=x.device, dtype=x.dtype)
            grid = (C * H,)
        BH = triton.next_power_of_2(H)
        BB = triton.next_power_of_2(B)
        _max_einsum[grid](x, out, C, H, W, B, self.dim, BH=BH, BB=BB)
        return out
