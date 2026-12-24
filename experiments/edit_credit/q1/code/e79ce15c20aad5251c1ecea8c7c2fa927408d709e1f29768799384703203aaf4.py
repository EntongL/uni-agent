import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_1d_kernel(x_ptr, out_ptr, n, clip_min, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.maximum(x, clip_min)
    cs = tl.cumsum(x, axis=0)
    tl.store(out_ptr + offs, cs, mask=mask)


@triton.jit
def _clip_cumsum_2d_kernel(x_ptr, out_ptr, rows, cols, clip_min, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    x = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0)
    x = tl.maximum(x, clip_min)
    cs = tl.cumsum(x, axis=0)
    tl.store(out_ptr + row * cols + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, cumsum_dim):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 1:
            n = x.numel()
            BLOCK = max(16, triton.next_power_of_2(n))
            _clip_cumsum_1d_kernel[(1,)](
                x, out, n, self.clip_min, BLOCK=BLOCK
            )
            return out
        # General ND: flatten into rows x cols with cumsum_dim as last axis.
        ndim = x.dim()
        cols = x.shape[self.cumsum_dim]
        rows = x.numel() // cols
        BLOCK = max(16, triton.next_power_of_2(cols))
        _clip_cumsum_2d_kernel[(rows,)](
            x, out, rows, cols, self.clip_min, BLOCK=BLOCK
        )
        return out
