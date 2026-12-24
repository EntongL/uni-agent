import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _select_kernel(x_ptr, buf_ptr, min_value, mask_value, n_elements,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & mask
    tl.store(buf_ptr + offs, xc, mask=sel)


@triton.jit
def _copy_kernel(src_ptr, dst_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    v = tl.load(src_ptr + offs, mask=m, other=0.0)
    tl.store(dst_ptr + offs, v, mask=m)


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
        cnt = int(torch.sum(
            torch.clamp_min(x, min=min_value).eq(mask_value).to(torch.int32)
        ).item())

        N = x.numel()
        BLOCK = 128
        buf = torch.zeros(N, dtype=x.dtype, device=device)
        _select_kernel[(triton.cdiv(N, BLOCK),)](
            x, buf, min_value, mask_value, N, BLOCK_SIZE=BLOCK)

        # 2) compact first cnt elements into output (both grids >= 1)
        out = torch.empty(N, dtype=x.dtype, device=device)
        _copy_kernel[(triton.cdiv(cnt, BLOCK),)](
            buf, out, cnt, BLOCK_SIZE=BLOCK)
        return out[:cnt]
