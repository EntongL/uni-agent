import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_loop_kernel(
    x_ptr, idx_ptr, out_ptr,
    N, C, H, W,
    K,
    total,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    HW = H * W
    for base in tl.range(pid, total, npg):
        offs = base + tl.arange(0, TILE)
        mask = offs < total
        # decomp flat output index (n,k,h,w)
        n = offs // (K * HW)
        r = offs % (K * HW)
        k = r // HW
        hw = r % HW
        h = hw // W
        w = hw % W
        idx_val = tl.load(idx_ptr + offs, mask=mask)
        x_off = ((n * C + idx_val) * H + h) * W + w
        val = tl.load(x_ptr + x_off, mask=mask) * 2.0
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        out = torch.empty_like(indices, dtype=x.dtype)
        N, C, H, W = x.shape
        K = indices.shape[1]
        total = indices.numel()
        TILE = 64
        grid = (triton.cdiv(total, TILE),)
        _mul_gather_loop_kernel[grid](
            x, indices, out,
            N, C, H, W, K,
            total,
            TILE=TILE,
        )
        return out
