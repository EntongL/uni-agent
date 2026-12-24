import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_rem_kernel(x_ptr, y_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    mx = tl.maximum(x, y)
    # remainder(mx, 2) == mx - 2*floor(mx/2); equivalent sign-of-dividend remainder for positive
    r = mx - 2.0 * tl.floor(mx * 0.5)
    tl.store(out_ptr + offsets, r, mask=mask)


@triton.jit
def _max_rem_loop_kernel(x_ptr, y_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    stride_p = tl.num_programs(0) * BLOCK_SIZE
    for off in tl.range(base, n_elem, stride_p):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elem
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        mx = tl.maximum(x, y)
        r = mx - 2.0 * tl.floor(mx * 0.5)
        tl.store(out_ptr + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        if n_elem <= BLOCK_SIZE * 512:
            grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
            _max_rem_kernel[grid](x, y, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        else:
            npg = 256
            _max_rem_loop_kernel[(npg,)](x, y, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
