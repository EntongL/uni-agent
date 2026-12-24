import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(
    x_ptr, out_ptr,
    scaling_factor,
    B, C, HW,
    TILE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs_p = tl.arange(0, TILE)
    offs_c = tl.arange(0, BLOCK_C)
    cc = (offs_c >= C)

    total = B * HW
    for start in range(pid, total, npg * TILE):
        pos = start + offs_p
        m_pos = pos < total
        b = pos // HW
        ihw = pos % HW
        base = b * (C * HW)
        # vals[p, c] at base + ihw[p] + c*HW
        ptr = x_ptr + base + ihw[:, None] + offs_c[None, :] * HW
        mask = m_pos[:, None] & (~cc[None, :])
        vals = tl.load(ptr, mask=mask, other=float("-inf"))
        mx = tl.max(vals, 1)
        o = vals * scaling_factor * mx[:, None]
        tl.store(out_ptr + base + ihw[:, None] + offs_c[None, :] * HW, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        TILE = 64
        BLOCK_C = max(1, triton.next_power_of_2(C))
        _max_multiply_kernel[(256,)](
            x, out,
            self.scaling_factor,
            B, C, HW,
            TILE=TILE, BLOCK_C=BLOCK_C,
        )
        return out
