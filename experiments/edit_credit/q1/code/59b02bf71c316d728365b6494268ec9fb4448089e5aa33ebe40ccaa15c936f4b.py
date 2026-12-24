import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim0_count_nonzero_kernel(
    X,
    OUT,
    M,          # number of rows (stride-0 dim)
    N,          # number of cols
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # grid: (cdiv(M, BM), cdiv(N, BN))
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mask2d = m_mask[:, None] & n_mask[None, :]

    base = offs_m[:, None] + offs_n[None, :] * M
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

    nz = tl.sum((s != 0.0).to(tl.int32), axis=0)   # [BN]
    out_ptrs = OUT + offs_n
    tl.store(out_ptrs, nz.to(tl.int64), mask=n_mask)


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
        out = torch.empty((N,), dtype=torch.int64, device=x.device)

        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softmax_dim0_count_nonzero_kernel[grid](
            x, out, M, N, BM=BM, BN=BN,
        )
        return out
