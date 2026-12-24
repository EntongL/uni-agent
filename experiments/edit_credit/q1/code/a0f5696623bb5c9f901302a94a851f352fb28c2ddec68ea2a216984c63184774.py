import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one full row of a 2D matrix.
    # X points at the row start; col_off indexes within the row.
    row = tl.program_id(0)
    col_off = tl.arange(0, BLOCK_SIZE)
    col_mask = col_off < N
    x = tl.load(X + col_off, mask=col_mask, other=0.0)
    x = tl.maximum(x, 0.0)
    keep = col_off <= row
    tl.store(Y + col_off, x, mask=keep & col_mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() >= 2:
            # torch.tril keeps dims 0..ndim-3 and masks only the last two dims.
            # So within each (b, c) block the tril pattern repeats every M rows.
            L, M, N = x.shape[:-2], x.shape[-2], x.shape[-1]
            X2 = x.view(L * M, N)
            Y2 = out.view(L * M, N)
            BN = _next_pow2(N)
            for g in range(0, L * M, M):
                # g..g+M rows share one 2D matrix; row index resets at g.
                _relu_tril_kernel[(M,)](X2[g], Y2[g], N, BLOCK_SIZE=BN)
        else:
            N = x.shape[0]
            BN = _next_pow2(N)
            _relu_tril_kernel[(1,)](x, out, N, BLOCK_SIZE=BN)
        return out


if __name__ == "__main__":
    x = torch.randn(16, 32, 64, 64)
    ref = torch.tril(torch.relu(x))
    got = ModelNew()(x)
    print(torch.allclose(ref, got), (ref - got).abs().max().item())
