import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(
    x_ptr,
    out_ptr,
    M, N, K, L,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N * K * L)

    m = offs // (N * K * L)
    r1 = offs % (N * K * L)
    n = r1 // (K * L)
    r2 = r1 % (K * L)
    k = r2 // L
    l = r2 % L

    src_m = M - 1 - m
    src_n = N - 1 - n
    src_flat = (((src_m * N) + src_n) * K + k) * L + l

    val = tl.load(x_ptr + src_flat, mask=mask)
    val = tl.maximum(tl.minimum(val, 1.0), -1.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        ndim = len(shape)
        # x has 4 dims (M, N, K, L)
        M, N, K, L = shape
        numel = M * N * K * L
        out = torch.empty_like(x)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _flip_clip_kernel[grid](x, out, M, N, K, L, BLOCK_SIZE=BLOCK_SIZE)
        return out
