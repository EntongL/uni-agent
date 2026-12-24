import torch
import triton
import triton.language as tl


@triton.jit
def _log_einsum_ji_kernel(X, Y, M, N,
                          BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    # Reference: einsum("ij->ji", log(x))  ==  transpose(log(x)).
    # x : (M, N) contiguous row-major.  y : (N, M) contiguous row-major.
    # y[i, j] = log(x[j, i])
    pid_i = tl.program_id(0)   # output row  i in [0, N)
    pid_j = tl.program_id(1)   # output col  j in [0, M)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)   # i in [0, N)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)   # j in [0, M)

    mask = (offs_i[:, None] < N) & (offs_j[None, :] < M)

    # x[j, i] tile: (BLOCK_I, BLOCK_J) with i down rows, j across cols.
    x_ptrs = X + offs_j[None, :] * N + offs_i[:, None]
    v = tl.load(x_ptrs, mask=mask, other=0.0)

    v = tl.log(v)

    # y[i, j] tile: contiguous row-major (N, M).
    y_ptrs = Y + offs_i[:, None] * M + offs_j[None, :]
    tl.store(y_ptrs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr="ij->ji"):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BLOCK_I = 32
        BLOCK_J = 32
        grid = (triton.cdiv(N, BLOCK_I), triton.cdiv(M, BLOCK_J))
        _log_einsum_ji_kernel[grid](x, y, M, N,
                                    BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return y
