import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(x_ptr, out_ptr, N, C, H, W,
                       BLOCK_H: tl.constexpr):
    # grid = (W * C,)
    # out[w, c] = sum_n max_h x[n, c, h, w]
    # x layout: [N, C, H, W], x[n,c,h,w] at x_ptr + n*C*H*W + c*H*W + h*W + w
    pid = tl.program_id(0)
    c_idx = pid // W
    w_idx = pid % W

    total = tl.zeros([1], dtype=x_ptr.dtype.element_ty)
    for n in range(0, N):
        h = tl.arange(0, BLOCK_H)
        mask_h = h < H
        vals = tl.load(x_ptr + n * C * H * W + c_idx * H * W + h * W + w_idx,
                       mask=mask_h, other=float('-inf'))
        total += tl.max(vals)

    tl.store(out_ptr + w_idx * C + c_idx, total)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((W, C), device=x.device, dtype=x.dtype)
        grid = (W * C,)
        _max_einsum_kernel[grid](
            x, out, N, C, H, W,
            BLOCK_H=128,
            num_warps=4,
        )
        return out
