import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_kernel(X, Out, clip_min,
                        R, S, N,
                        BLOCK: tl.constexpr):
    # X and Out are contiguous [R, S, N]; cumsum is taken along the last
    # (contiguous) axis N. Fixed grid of 256 programs; each program loops
    # over (r, s) rows via tl.program_id / tl.num_programs.
    row0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = R * S
    for row in range(row0, total, nprog):
        r = row // S
        s = row % S
        base = X + (r * S + s) * N
        obase = Out + (r * S + s) * N
        acc = 0.0
        for off in range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < N
            x = tl.load(base + idx, mask=mask, other=0.0)
            x = tl.maximum(x, clip_min)
            cs = tl.cumsum(x, axis=0)
            tl.store(obase + idx, acc + cs, mask=mask)
            acc += tl.sum(x, axis=0)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, cumsum_dim):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        out = torch.empty_like(x)
        if x.dim() == 1:
            N = x.shape[0]
            _clip_cumsum_kernel[(256,)](x, out, self.clip_min, 1, 1, N,
                                        BLOCK=1024)
        else:
            d = self.cumsum_dim
            shape = x.shape
            N = shape[d]
            if d == x.dim() - 1:
                S = 1
                R = x.numel() // N
            else:
                S = shape[d + 1]
                R = x.numel() // (S * N)
            grid = (256,)
            _clip_cumsum_kernel[grid](x, out, self.clip_min, R, S, N,
                                      BLOCK=1024)
        return out
