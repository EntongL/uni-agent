import torch
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_hardtanh_logsumexp_kernel(
    X_ptr, OUT_ptr,
    M, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X_ptr + row * N

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_base + cols, mask=mask, other=float('-inf'))
    # hardsigmoid: relu6(x + 3) / 6
    hs = tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0) / 6.0
    # hardtanh: clamp to [1, 6]
    ht = tl.maximum(tl.minimum(hs, 6.0), 1.0)

    # logsumexp: max + log(sum(exp(x - max)))
    m = tl.max(ht, axis=0)
    e = tl.exp(ht - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s)

    out_ptr = OUT_ptr + row
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6
        self.M = size[0]
        self.N = size[1]

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _hardsigmoid_hardtanh_logsumexp_kernel[(M,)](
            x, out, M, N,
            BLOCK_N=BLOCK_N,
        )
        return out
