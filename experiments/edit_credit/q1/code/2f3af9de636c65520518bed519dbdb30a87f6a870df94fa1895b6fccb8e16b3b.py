import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    eps,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    base = X_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # ReLU

    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W_ptr + offs, mask=mask, other=0.0)

    y = x * rstd * w
    tl.store(Y_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        orig_shape = x.shape
        x2d = x.view(-1, self.embedding_dim)
        M, N = x2d.shape

        y = torch.empty_like(x2d)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_rmsnorm_kernel[(M,)](
            x2d,
            self.weight,
            y,
            self.eps,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return y.view(orig_shape)
