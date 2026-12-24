import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_kernel(X, MeanOut, AmaxOut,
                      M, N,
                      BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    # sum for mean
    s = tl.sum(x, axis=0)
    mx = tl.max(x, axis=0)
    mean_val = s / N
    tl.store(MeanOut + row, mean_val)
    tl.store(AmaxOut + row, mx)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        x = x.contiguous()
        dim = self.dimension
        # Reduce over `dim`. Generalize: move reduced dim to last, flatten rest.
        # For the given case x is 2D (M, N) with dim=1.
        shape = list(x.shape)
        Rd = shape[dim]
        # Build output shape: remove dim
        out_shape = [s for i, s in enumerate(shape) if i != dim]
        # Number of output rows = product of out_shape
        n_out = 1
        for s in out_shape:
            n_out *= s

        # We handle the general reduction by permuting so reduced dim is last.
        # permute: move dim to last position
        perm = [i for i in range(x.dim()) if i != dim] + [dim]
        xp = x.permute(perm).contiguous()  # shape: out_shape + [Rd]
        xp2 = xp.reshape(n_out, Rd)

        mean_out = torch.empty(out_shape, device=x.device, dtype=xp2.dtype)
        amax_out = torch.empty(out_shape, device=x.device, dtype=xp2.dtype)

        BLOCK_N = triton.next_power_of_2(Rd)
        _mean_amax_kernel[(n_out,)](xp2, mean_out, amax_out, n_out, Rd, BLOCK_N=BLOCK_N)

        mean_out = mean_out.reshape(out_shape)
        amax_out = amax_out.reshape(out_shape)
        return mean_out, amax_out
