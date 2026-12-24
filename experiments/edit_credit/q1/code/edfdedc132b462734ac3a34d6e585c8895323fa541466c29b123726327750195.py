import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_lastdim_kernel(X, MeanOut, AmaxOut,
                              M, N,
                              BLOCK_N: tl.constexpr):
    # Each program reduces one row (length N) of a 2D (M, N) tensor.
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    s = tl.sum(tl.where(mask, x, 0.0), axis=0)
    mx = tl.max(tl.where(mask, x, float("-inf")), axis=0)
    tl.store(MeanOut + row, s / N)
    tl.store(AmaxOut + row, mx)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        dim = self.dimension
        xshape = x.shape
        # Reduce over `dim`. Move reduced axis to the last position so the
        # Triton kernel can treat it as a contiguous row reduction.
        if dim == x.dim() - 1:
            lead = x
            lead_shape = list(xshape[:-1])
        else:
            perm = [i for i in range(x.dim()) if i != dim] + [dim]
            lead = x.permute(perm).contiguous()
            lead_shape = list(lead.shape[:-1])
        Rd = xshape[dim]
        n_out = 1
        for s in lead_shape:
            n_out *= s
        lead2 = lead.reshape(n_out, Rd)

        out_shape = [xshape[i] for i in range(x.dim()) if i != dim]
        mean_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        amax_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(Rd)
        _mean_amax_lastdim_kernel[(n_out,)](
            lead2, mean_out, amax_out, n_out, Rd, BLOCK_N=BLOCK_N)

        return mean_out.reshape(out_shape), amax_out.reshape(out_shape)
