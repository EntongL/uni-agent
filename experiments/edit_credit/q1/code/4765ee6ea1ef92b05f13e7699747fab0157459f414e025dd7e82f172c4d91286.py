import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.arange(0, BLOCK_SIZE)
    col_mask = col_off < N
    x = tl.load(X + row * N + col_off, mask=col_mask, other=0.0)
    x = tl.maximum(x, 0.0)
    mask = col_off <= row
    tl.store(Y + row * N + col_off, x, mask=mask & col_mask)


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
        # Flatten leading dims; tril operates on the last two dims.
        if x.dim() >= 2:
            lead, M, N = x.shape[:-2], x.shape[-2], x.shape[-1]
            X2 = x.view(-1, N)
            Y2 = out.view(-1, N)
            L = X2.shape[0]
            BM = _next_pow2(M)
            BN = _next_pow2(N)
            for i in range(0, L, BM):
                x_ptr = X2[i]
                y_ptr = Y2[i]
                _relu_tril_kernel[(BM,)](x_ptr, y_ptr, N, BLOCK_SIZE=BN)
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
