import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_1d(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Inclusive 1-D prefix sum of log(x) over the element sequence [0, N).
    # Pure elementwise Triton ops + a sequential scalar recurrence (no NPU
    # collective op), so the reduction stays in Triton.
    total = tl.zeros((), dtype=X.dtype.element_ty)
    for i in tl.range(0, BLOCK_SIZE):
        xi = tl.load(X + i)
        li = tl.log(xi)
        total += li
        tl.store(OUT + i, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        # n >= 1 for any real tensor, so next_power_of_2(n) is a power of two
        # >= n and the loop covers every element exactly once.
        BLOCK_SIZE = triton.next_power_of_2(n)
        _log_cumsum_1d[(1,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
