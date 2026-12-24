import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_kernel(X, Out, clip_min,
                        R, S, N,
                        BLOCK: tl.constexpr):
    # X and Out are contiguous [R, S, N]; cumsum is taken along the last
    # (contiguous) axis N. Each program handles one (r, s) row.
    pid = tl.program_id(0)
    r = pid // S
    s = pid % S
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
            _clip_cumsum_kernel[(1,)](x, out, self.clip_min, 1, 1, N,
                                      BLOCK=1024)
        else:
            d = self.cumsum_dim
            shape = x.shape
            N = shape[d]
            # Build contiguous layout [R, S, N] where S is the size of the
            # axis that becomes contiguous with N, R is everything else.
            if d == x.dim() - 1:
                S = 1
                R = x.numel() // N
            else:
                S = shape[d + 1]
                R = x.numel() // (S * N)
            grid = (R * S,)
            _clip_cumsum_kernel[grid](x, out, self.clip_min, R, S, N,
                                      BLOCK=1024)
        return out
