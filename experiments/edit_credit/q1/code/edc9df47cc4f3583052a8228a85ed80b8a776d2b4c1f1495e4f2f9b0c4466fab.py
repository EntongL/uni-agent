import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(
    X, Y, OUT,
    M, N,
    BLOCK: tl.constexpr,
):
    # Reference: out = torch.sum(torch.eq(x, y), dim=0)
    # Each program owns one column j (of length M) and accumulates the count of
    # rows i for which X[i, j] == Y[i, j], storing that count into OUT[j].
    col = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(0, M, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < M
        x = tl.load(X + offs * N + col, mask=mask)
        y = tl.load(Y + offs * N + col, mask=mask)
        acc += tl.where(mask, (x == y).to(tl.int32), 0)
    tl.store(OUT + col, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((N,), device=x.device, dtype=torch.int64)
        _eq_sum_kernel[(N,)](x, y, out, M, N, BLOCK=64)
        return out
