import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_kernel(X, Out, clip_min, N, BLOCK: tl.constexpr):
    # 1D cumsum along the last (only) dimension; each program handles a row.
    row = tl.program_id(0)
    base = X + row * N
    obase = Out + row * N
    acc = 0.0
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0)
        x = tl.maximum(x, clip_min)
        # exclusive prefix + current element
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
            grid = (1,)
            _clip_cumsum_kernel[grid](x, out, self.clip_min, N, BLOCK=1024)
        else:
            # Move cumsum_dim to the last axis, treat rest as rows.
            x_t = x.movedim(self.cumsum_dim, -1)
            out_t = out.movedim(self.cumsum_dim, -1)
            N = x_t.shape[-1]
            rows = x_t.numel() // N
            grid = (rows,)
            _clip_cumsum_kernel[grid](x_t, out_t, self.clip_min, N, BLOCK=1024)
        return out
