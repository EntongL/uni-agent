import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim0_count_nonzero_kernel(
    X,
    OUT,
    M,          # size of dim0 (softmax dim, axis 0) = output length
    N,          # size of dim1 (count_nonzero dim, axis 1)
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # grid: (cdiv(M, BM), cdiv(N, BN))
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)   # axis 0 (row)
    offs_n = pid_n * BN + tl.arange(0, BN)   # axis 1 (col)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mask2d = m_mask[:, None] & n_mask[None, :]

    # row-major contiguous: element [i, j] at i * N + j
    base = offs_m[:, None] * N + offs_n[None, :]
    ptrs = X + base
    # OOB lanes: large finite negative so they contribute ~0 after exp and never
    # become -inf (keeps reductions finite and avoids tl.isinf).
    x = tl.load(ptrs, mask=mask2d, other=-1e30)

    # softmax along dim 0 (reduction over rows / axis 0 of the 2D tile)
    x_max = tl.max(x, axis=0)            # [BN]
    e = tl.exp(x - x_max[None, :])
    denom = tl.sum(e, axis=0)            # [BN]
    denom = tl.where(denom == 0.0, 1.0, denom)
    s = e / denom[None, :]               # [BM, BN]

    # count_nonzero along dim 1 (reduction over cols / axis 1) -> per row [BM]
    # Multiple column-tiles contribute, so accumulate with atomic_add.
    nz = tl.sum((s != 0.0).to(tl.int32), axis=1)   # [BM]
    out_ptrs = OUT + offs_m
    tl.atomic_add(out_ptrs, nz, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2:
            M, N = x.shape
        else:
            M = x.size(self.input_size)
            N = x.size(self.output_size)
        # output length = size of the softmax dim (axis 0) = M
        out = torch.zeros((M,), dtype=torch.int64, device=x.device)

        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softmax_dim0_count_nonzero_kernel[grid](
            x, out, M, N, BM=BM, BN=BN,
        )
        return out
