import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_addcmul_kernel(X, Y, Z, Out,
                            batch_size, dimension,
                            BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr,
                            BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    n_blocks = dimension // BLOCK_N
    pid_m = pid // n_blocks
    pid_n = pid % n_blocks

    batch = pid_m // (dimension // BLOCK_M)
    pid_m_in = pid_m % (dimension // BLOCK_M)

    offs_m = pid_m_in * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_base = X + batch * dimension * dimension
    y_base = Y + batch * dimension * dimension
    z_base = Z + batch * dimension * dimension

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, dimension, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        x = tl.load(x_base + offs_m[:, None] * dimension + offs_k[None, :])
        y = tl.load(y_base + offs_k[:, None] * dimension + offs_n[None, :])
        acc += tl.dot(x, y)

    z = tl.load(z_base + offs_m[:, None] * dimension + offs_n[None, :])
    y2 = tl.load(y_base + offs_m[:, None] * dimension + offs_n[None, :])
    result = acc + z * y2

    out_base = Out + batch * dimension * dimension
    tl.store(out_base + offs_m[:, None] * dimension + offs_n[None, :], result)


def _launch(x, y, z, out, batch_size, dimension):
    BLOCK_M = 16
    BLOCK_N = 16
    BLOCK_K = 16
    grid = (batch_size * (dimension // BLOCK_M) * (dimension // BLOCK_N),)
    _matmul_addcmul_kernel[grid](
        x, y, z, out,
        batch_size, dimension,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x, y, z):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        dimension = self.dimension
        _launch(x, y, z, out, batch_size, dimension)
        return out
