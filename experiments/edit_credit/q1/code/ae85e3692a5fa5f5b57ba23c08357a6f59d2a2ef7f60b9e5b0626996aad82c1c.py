import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    B, C, H, W, F,
    out_H, out_W,
    TILE: tl.constexpr,
):
    b = tl.program_id(0)
    oh = tl.program_id(1)
    z = tl.program_id(2)
    c = z // out_W
    ow = z % out_W

    x_base = x_ptr + (b * C + c) * H * W
    idx_base = idx_ptr + (b * C + c) * F * W

    H_per = H // out_H
    W_per = W // out_W
    h_start = oh * H_per
    w_start = ow * W_per
    n_elem = H_per * W_per

    acc = tl.zeros((TILE,), dtype=tl.float32)
    for base in tl.range(0, n_elem, TILE):
        offs = base + tl.arange(0, TILE)
        f = offs // W_per
        wp = offs % W_per
        h = h_start + f
        w = w_start + wp
        idx = tl.load(idx_base + f * W + wp)
        val = tl.load(x_base + h * W + idx)
        acc += val
    out_val = tl.sum(acc) / n_elem
    tl.store(out_ptr + ((b * C + c) * out_H + oh) * out_W + ow, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        F = self.num_features
        out_H, out_W = self.pool.output_size
        out = torch.empty((B, C, out_H, out_W), device=x.device, dtype=x.dtype)

        TILE = 128
        _gather_pool_kernel[(B, out_H, C * out_W)](
            x, indices, out,
            B, C, H, W, F,
            out_H, out_W,
            TILE=TILE,
        )
        return out
