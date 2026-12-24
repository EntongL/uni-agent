import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Y, M, N, diagonal,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Row-major contiguous 2D [M, N]; stride is N. N is passed in but the
    # element offsets are built from the tensor's own shape below via M/N.
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0)

    # torch.triu(x, diagonal=d): keep where col - row >= d  (row - col <= -d)
    keep = (offs_m[:, None] - offs_n[None, :]) <= (-diagonal)
    x = tl.where(keep, x, 0.0)

    # torch.remainder(x, 3): floored, r = x - floor(x/3)*3, in [0,3)
    r = x - tl.floor(x / 3.0) * 3.0

    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], r,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    # get_init_inputs() returns [x.shape[1], 0] == [N, diagonal], so the
    # harness calls ModelNew(N, diagonal). Match that call signature exactly.
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal
        # N is the number of columns. input_shape may be the scalar N or a
        # full shape tuple; derive N defensively.
        if isinstance(input_shape, (tuple, list)):
            self.N = int(input_shape[-1])
        else:
            self.N = int(input_shape)

    def forward(self, x):
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_remainder_kernel[grid](x, y, M, N, self.diagonal,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
