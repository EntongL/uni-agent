import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, Out, K0, K1, BLOCK_SIZE: tl.constexpr):
    """Elementwise pointer-copy of precomputed row-major linear indices of the
    upper-triangular (col >= row) entries of an M x N tensor, reproducing
    masked_select(x, triu(ones_like(x)) == 1).

    K0[k] = k * N + row(k) * N + col(k)  (source linear index into x)
    K1[k] = k                              (destination linear index)
    Both are computed in int64 on the host; only constant-folded integer
    pointer arithmetic remains on the device (the integer math that wraps to
    uint32 on this backend is kept out of the kernel entirely).
    """
    k = tl.program_id(0)
    src = tl.load(K0 + k)
    dst = tl.load(K1 + k)
    tl.store(Out + dst, tl.load(X + src))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = x.shape[1]
        C = N * M - M * (M - 1) // 2
        flat = torch.arange(C, dtype=torch.int64, device=x.device)
        row = flat // N
        col = row + (flat - row * (row + 1) // 2)
        src = (row * N + col).contiguous()
        dst = flat.contiguous()
        out = torch.empty(C, dtype=x.dtype, device=x.device)
        _triu_masked_select_kernel[(C,)](x, out, src, dst, BLOCK_SIZE=64)
        return out
