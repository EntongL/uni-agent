import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(
    X, Y, OUT,
    M, N,
    SUM_DIM,
    BLOCK: tl.constexpr,
):
    # Computes the per-output-element count of (X == Y) summed along SUM_DIM.
    #
    # SUM_DIM == 0: each program owns one column j (of length M) and sums the
    #               boolean equality over the M rows -> OUT[j].
    # SUM_DIM == 1: each program owns one row i (of length N) and sums the
    #               boolean equality over the N columns -> OUT[i].
    pid = tl.program_id(0)

    if SUM_DIM == 0:
        acc = tl.zeros((BLOCK,), dtype=tl.int32)
        for start in range(0, M, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < M
            x = tl.load(X + offs * N + pid, mask=mask)
            y = tl.load(Y + offs * N + pid, mask=mask)
            acc += tl.where(mask, (x == y).to(tl.int32), 0)
        tl.store(OUT + pid, tl.sum(acc, axis=0))
    else:
        acc = tl.zeros((BLOCK,), dtype=tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            x = tl.load(X + pid * N + offs, mask=mask)
            y = tl.load(Y + pid * N + offs, mask=mask)
            acc += tl.where(mask, (x == y).to(tl.int32), 0)
        tl.store(OUT + pid, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape[0], x.shape[1]

        if self.input_size == 0:
            out = torch.empty((N,), device=x.device, dtype=torch.int64)
            _eq_sum_kernel[(N,)](x, y, out, M, N, 0, BLOCK=64)
            return out

        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        _eq_sum_kernel[(M,)](x, y, out, M, N, 1, BLOCK=64)
        return out
