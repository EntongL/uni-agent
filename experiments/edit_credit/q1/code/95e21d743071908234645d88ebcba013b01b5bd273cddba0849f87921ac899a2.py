import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(
    X, Y, Out,
    M, N,
    sum_dim,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Reference:
        eq = torch.eq(x, y)              # elementwise, shape (M, N)
        out = torch.sum(eq, dim=sum_dim)

    sum_dim == 0  -> out shape (N,): out[j] = sum_i (x[i,j] == y[i,j])
    sum_dim == 1  -> out shape (M,): out[i] = sum_j (x[i,j] == y[i,j])

    A fixed grid of 256 programs is launched. Each program handles a
    strided set of output tiles, looping with tl.num_programs(0).
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    if sum_dim == 0:
        # output axis is the column (j); reduce over rows (i)
        for col in tl.range(pid, N, nprog):
            offs_m = tl.arange(0, BLOCK_M)
            offs_n = col + tl.arange(0, BLOCK_N)
            mask_m = offs_m < M
            mask_n = offs_n < N
            mask = mask_m[:, None] & mask_n[None, :]
            x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
            y = tl.load(Y + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
            eq = (x == y).to(tl.int32)
            s = tl.sum(eq, axis=0)
            tl.store(Out + offs_n, s, mask=mask_n)
    else:
        # output axis is the row (i); reduce over columns (j)
        for row in tl.range(pid, M, nprog):
            offs_m = row + tl.arange(0, BLOCK_M)
            offs_n = tl.arange(0, BLOCK_N)
            mask_m = offs_m < M
            mask_n = offs_n < N
            mask = mask_m[:, None] & mask_n[None, :]
            x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
            y = tl.load(Y + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
            eq = (x == y).to(tl.int32)
            s = tl.sum(eq, axis=1)
            tl.store(Out + offs_m, s, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        sum_dim = int(self.input_size)
        out = torch.empty((N,) if sum_dim == 0 else (M,), dtype=torch.int64, device=x.device)

        # fixed grid of 256 programs; the kernel loops with tl.num_programs(0)
        grid = (256,)

        _eq_sum_kernel[grid](
            x, y, out,
            M, N,
            sum_dim,
            BLOCK_M=64,
            BLOCK_N=64,
        )
        return out
