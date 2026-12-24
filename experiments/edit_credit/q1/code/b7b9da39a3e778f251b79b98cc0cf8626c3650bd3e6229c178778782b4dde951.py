import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, out_ptr, mean_ptr,
                         R, S, N,
                         BLOCK_R: tl.constexpr, BLOCK_S: tl.constexpr):
    # x is contiguous with logical layout [N, R, S] where R = x.shape[mean_dim]
    # (the reduction axis), N = prod(shape[:mean_dim]) and S = prod(shape[mean_dim+1:]).
    # out[n, s] = (1/R) * sum_r x[n, r, s] + mean
    # element (n, r, s) lives at flat index ((n*R + r)*S + s).
    pid = tl.program_id(0)
    n_base = pid * R * S

    s_sum = tl.zeros((BLOCK_S,), dtype=x_ptr.dtype.element_ty)
    for r0 in range(0, R, BLOCK_R):
        r_offs = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        for s0 in range(0, S, BLOCK_S):
            s_offs = s0 + tl.arange(0, BLOCK_S)
            s_mask = s_offs < S
            offs = n_base + r_offs[:, None] * S + s_offs[None, :]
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

        # N = product of dims strictly before the reduction axis.
        N = 1
        for d in range(md):
            N *= x.shape[d]
        # S = product of dims strictly after the reduction axis.
        S = 1
        for d in range(md + 1, ndim):
            S *= x.shape[d]

        # Reduced shape: the input shape with the mean_dim axis removed.
        out_shape = list(x.shape)
        del out_shape[md]

        out = torch.empty((N, S), dtype=x.dtype, device=x.device)

        BLOCK_R = 32
        BLOCK_S = 32
        _flatten_mean_kernel[(N,)](
            x, out, self.mean,
            R, S, N,
            BLOCK_R=BLOCK_R, BLOCK_S=BLOCK_S,
        )
        return out.reshape(out_shape)
