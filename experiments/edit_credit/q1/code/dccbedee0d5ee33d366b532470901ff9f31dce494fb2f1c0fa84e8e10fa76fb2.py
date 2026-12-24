import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_hardtanh_logsumexp_kernel(
    X_ptr,
    OUT_ptr,
    M, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(X_ptr + row * N + cols, mask=mask)

    # hardsigmoid with default beta=1, lambda=0.5: relu6(x + 3) / 6
    x = tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0) / 6.0

    # hardtanh with min_val=1, max_val=6
    x = tl.maximum(tl.minimum(x, 6.0), 1.0)

    # logsumexp along dim=1 (reduction over N)
    m = tl.max(x, axis=0)
    # Handle case where m might be -inf (shouldn't happen here but for safety)
    sum_exp = tl.sum(tl.exp(x - m), axis=0)
    result = m + tl.log(sum_exp)

    tl.store(OUT_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6
        self.M = size[0]
        self.N = size[1]

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _hardsigmoid_hardtanh_logsumexp_kernel[(M,)](
            x, out, M, N,
            BLOCK_N=BLOCK_N,
        )
        return out
