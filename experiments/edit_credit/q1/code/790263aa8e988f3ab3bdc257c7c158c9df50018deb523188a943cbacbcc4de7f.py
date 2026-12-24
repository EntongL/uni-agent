import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad1d_kernel(
    x_ptr, out_ptr,
    N, L, L_out,
    pad_left, value,
    BLOCK: tl.constexpr,
):
    # total output tiles = N * L_out (each tile handles BLOCK columns of one row)
    total = N * L_out
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for t in tl.range(pid, total, nprog):
        row = t // L_out
        col0 = (t % L_out) * BLOCK
        cols = col0 + tl.arange(0, BLOCK)
        mask = cols < L_out
        src = cols - pad_left
        src_mask = mask & (src >= 0) & (src < L)
        x = tl.load(x_ptr + row * L + src, mask=src_mask, other=0.0)
        y = tl.rsqrt(x)
        y = tl.where(src_mask, y, value)
        tl.store(out_ptr + row * L_out + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.pad_left = int(padding[0])
        self.pad_right = int(padding[1])
        self.value = float(value)

    def forward(self, x):
        N, C, L = x.shape
        L_out = L + self.pad_left + self.pad_right
        out = torch.empty((N, C, L_out), device=x.device, dtype=x.dtype)
        BLOCK = 128
        _rsqrt_pad1d_kernel[(256,)](
            x, out,
            N * C, L, L_out,
            self.pad_left, self.value,
            BLOCK=BLOCK,
        )
        return out
