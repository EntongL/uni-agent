import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel_contig(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one contiguous reduction row of length N.
    # out[i] = (inclusive cumulative sum of the row up to i) - 1
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * N

    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        cs = tl.cumsum(x, axis=0)
        cs = cs - 1.0
        tl.store(out_ptr + base + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = list(x.shape)
        n_dim = self.dim % x.dim()
        N = shape[n_dim]
        out = torch.empty_like(x)

        # Number of independent rows = product of all dims except n_dim
        num_rows = 1
        for i in range(x.dim()):
            if i != n_dim:
                num_rows *= shape[i]

        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        grid = (num_rows,)
        _cumsum_kernel_contig[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
