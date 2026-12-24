import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_dim1_kernel(X, OUT,
                         K, N,
                         KBLK: tl.constexpr,
                         BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_k = tl.arange(0, KBLK)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < N

    x_ptrs = X + pid_m * (K * N) + offs_k[:, None] * N + offs_n[None, :]
    mask = (offs_k[:, None] < K) & mask_n[None, :]

    x = tl.load(x_ptrs, mask=mask, other=0.0)
    e = tl.erf(x)
    nz = (e != 0.0).to(tl.int32)
    rowmax = tl.max(nz, 0)                      # [BLOCK_SIZE]
    row = tl.reshape(rowmax, (BLOCK_SIZE, 1))
    anycol = tl.sum(row, 0)                     # scalar: 0/1
    res = (anycol != 0).to(tl.int8)             # [BLOCK_SIZE]

    out_ptrs = OUT + pid_m * N + offs_n
    tl.store(out_ptrs, res, mask=mask_n)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, K, N = x.shape
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        NBLK = 16
        KBLK = _next_pow2(K)
        grid = (M, triton.cdiv(N, NBLK))
        _erf_any_dim1_kernel[grid](x, out, K, N, KBLK=KBLK, BLOCK_SIZE=NBLK)
        return out


if __name__ == "__main__":
    x = torch.randn(16, 100, 50)
    ref = torch.any(torch.erf(x), dim=1)
    got = ModelNew()(x)
    print("match:", torch.equal(ref, got))
    print("ref dtype:", ref.dtype, "got dtype:", got.dtype)
