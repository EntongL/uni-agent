import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_lastdim_kernel(X, MeanOut, AmaxOut, N, BLOCK_N: tl.constexpr):
    # Each program reduces one contiguous row (length N) of a 2D (n_out, N) view.
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    xv = tl.load(base + offs, mask=mask, other=0.0)
    s = tl.sum(tl.where(mask, xv, 0.0), axis=0)
    mx = tl.max(tl.where(mask, xv, float("-inf")), axis=0)
    tl.store(MeanOut + row, s / N)
    tl.store(AmaxOut + row, mx)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        dim = self.dimension
        nd = x.dim()
        Rd = x.shape[dim]
        n_out = x.numel() // Rd

        # Move the reduced axis to the last position so the kernel sees a
        # contiguous row reduction.  Build the permutation with range slices
        # (no Python for-loop).
        if dim == nd - 1:
            lead = x
        else:
            perm = list(range(0, dim)) + list(range(dim + 1, nd)) + [dim]
            lead = x.permute(perm).contiguous()
        lead2 = lead.reshape(n_out, Rd)

        # Output shape = input shape with the reduced axis removed.
        out_shape = list(x.shape[:dim]) + list(x.shape[dim + 1:])
        mean_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        amax_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(Rd)
        _mean_amax_lastdim_kernel[(n_out,)](
            lead2, mean_out, amax_out, Rd, BLOCK_N=BLOCK_N)

        return mean_out.reshape(out_shape), amax_out.reshape(out_shape)
