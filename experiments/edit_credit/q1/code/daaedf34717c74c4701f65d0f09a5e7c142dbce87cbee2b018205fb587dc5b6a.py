import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, out_ptr, mean_ptr,
                         R, S, N, OUT_TOTAL,
                         BLOCK_R: tl.constexpr, BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * R * S

    # Reduce over the mean_dim axis (R elements), keep the rest (S) as output.
    s_sum = tl.zeros((BLOCK_S,), dtype=x_ptr.dtype.element_ty)
    for r0 in range(0, R, BLOCK_R):
        r_offs = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        for s0 in range(0, S, BLOCK_S):
            s_offs = s0 + tl.arange(0, BLOCK_S)
            s_mask = s_offs < S
            offs = base + r_offs[:, None] * S + s_offs[None, :]
            mask = r_mask[:, None] & s_mask[None, :]
            val = tl.load(x_ptr + offs, mask=mask, other=0.0)
            s_sum += tl.sum(val, axis=0)

    mean = tl.load(mean_ptr)
    for s0 in range(0, S, BLOCK_S):
        s_offs = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_offs < S
        res = s_sum / R + mean
        tl.store(out_ptr + pid * S + s_offs, res, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        ndim = x.dim()
        md = self.mean_dim
        if md < 0:
            md = ndim + md
        R = x.shape[md]

        pre = 1
        for d in range(md):
            pre *= x.shape[d]
        post = 1
        for d in range(md + 1, ndim):
            post *= x.shape[d]

        N = pre
        S = post
        out = torch.empty((N, S), dtype=x.dtype, device=x.device)

        BLOCK_R = 32
        BLOCK_S = 32
        _flatten_mean_kernel[(N,)](
            x, out, self.mean,
            R, S, N, N * S,
            BLOCK_R=BLOCK_R, BLOCK_S=BLOCK_S,
        )
        return out.view(x.shape)
