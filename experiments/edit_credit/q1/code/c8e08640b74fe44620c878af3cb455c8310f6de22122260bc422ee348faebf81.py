import torch
import triton
import triton.language as tl


@triton.jit
def _row_mean_amax_kernel(X, MeanOut, AmaxOut,
                          N,
                          BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    base = pid_m * N
    mask_n = offs_n < N
    x = tl.load(X + base + offs_n, mask=mask_n, other=0.0)
    s = tl.sum(x, axis=0)
    cnt = tl.sum(tl.where(mask_n, 1.0, 0.0), axis=0)
    mean = s / cnt
    amax = tl.max(tl.where(mask_n, x, float('-inf')), axis=0)
    tl.store(MeanOut + pid_m, mean)
    tl.store(AmaxOut + pid_m, amax)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        dim = self.dimension
        ndim = x.dim()

        # Move reduced dim to last so each output row is a contiguous reduction.
        if dim == ndim - 1:
            reduced = x.contiguous()
            rds = x.shape[-1]
            out_shape = list(x.shape[:-1])
        else:
            xr = torch.move_dim(x, dim, ndim - 1).contiguous()
            reduced = xr
            rds = x.shape[dim]
            out_shape = [s for i, s in enumerate(x.shape) if i != dim]

        M = reduced.numel() // rds
        mean_out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        amax_out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_N = max(triton.next_power_of_2(rds), 1)
        grid = (M,)
        _row_mean_amax_kernel[grid](reduced, mean_out, amax_out, rds,
                                    BLOCK_N=BLOCK_N)
        return mean_out, amax_out
