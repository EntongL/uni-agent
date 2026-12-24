import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_dim0_kernel(X, Y, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    base = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    # Load the tile and compute log.
    x = tl.load(X + base, mask=mask, other=0.0)
    x = tl.log(x)

    # Inclusive cumulative sum along dim 0 (the row axis, axis 0 of the tile).
    out = tl.cumsum(x, axis=0)

    tl.store(Y + base, out, mask=mask)


def _log_cumsum_dim0(x):
    x = x.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)

    BLOCK_M = 16
    BLOCK_N = 16
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _log_cumsum_dim0_kernel[grid](x, y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        if x.dim() == 1:
            # 1-D: a single sequence over the whole tensor.
            M = x.shape[0]
            xc = x.contiguous()
            y = torch.empty_like(xc)
            BLOCK_M = 16
            grid = (triton.cdiv(M, BLOCK_M), 1)
            _log_cumsum_dim0_kernel[grid](xc, y, M, 1, BLOCK_M=BLOCK_M, BLOCK_N=1)
            return y
        return _log_cumsum_dim0(x)
