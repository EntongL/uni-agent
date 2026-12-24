import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_kernel(x_ptr, out_ptr, n, clip_min, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.maximum(x, clip_min)
    cs = tl.cumsum(x, axis=0)
    tl.store(out_ptr + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, cumsum_dim):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        if BLOCK < 16:
            BLOCK = 16
        _clip_cumsum_kernel[(1,)](
            x, out, n, self.clip_min, BLOCK=BLOCK
        )
        return out
