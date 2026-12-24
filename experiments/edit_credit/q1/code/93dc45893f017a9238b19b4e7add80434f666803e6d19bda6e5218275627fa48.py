import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _select_kernel(x_ptr, out_ptr, min_value, mask_value, n_elements,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & mask
    vals = tl.where(sel, xc, 0.0)
    tl.store(out_ptr + offs, vals, mask=sel)


@triton.jit
def _gather_kernel(buf_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    v = tl.load(buf_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        device = x.device
        min_value = float(self.min_value)
        mask_value = float(self.mask_value)

        # 1) count of kept elements = sum(clamp_min(x,min) == mask)
        cnt_t = torch.sum(
            torch.clamp_min(x, min=min_value).eq(mask_value).to(torch.int32)
        )

        # 2) scatter kept values in original row-major order into a buffer
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        buf = torch.empty(N, dtype=x.dtype, device=device)
        _select_kernel[(grid,)](buf, buf, min_value, mask_value, N,
                                BLOCK_SIZE=BLOCK)

        # 3) compact the first cnt elements into the output
        out = torch.empty(cnt_t, dtype=x.dtype, device=device)
        grid2 = (triton.cdiv(cnt_t, BLOCK),)
        _gather_kernel[(grid2,)](buf, out, cnt_t, BLOCK_SIZE=BLOCK)
        return out
