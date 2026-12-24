import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_kernel(X, Out, N, clip_min, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.maximum(x, clip_min)
    c = tl.cumsum(x, axis=0)
    tl.store(Out + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, cumsum_dim):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        grid = (1,)
        _clip_cumsum_kernel[grid](
            x, out, N, self.clip_min, BLOCK=BLOCK, num_warps=4
        )
        return out
