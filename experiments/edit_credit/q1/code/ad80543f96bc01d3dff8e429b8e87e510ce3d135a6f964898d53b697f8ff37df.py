import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    n_per_row = N // BLOCK_N
    m_idx = pid // n_per_row
    n_idx = pid % n_per_row
    m_off = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for c in tl.range(0, C):
        base = X + c * M * N
        for n0 in tl.range(0, N, BLOCK_N):
            n_off = n0 + tl.arange(0, BLOCK_N)
            n_mask = n_off < N
            mask = m_mask[:, None] & n_mask[None, :]
            v = tl.load(base + m_off[:, None] * N + n_off[None, :], mask=mask, other=0.0)
            v = tl.maximum(v, 0.0)
            gelu = v * 0.5 * (1.0 + tl.math.erf(v * 0.7071067811865476))
            acc = tl.maximum(acc, tl.max(gelu, axis=1))
    n_off = n_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(Out + m_off[:, None] * N + n_off[None, :], acc[:, None], mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 4:
            B, C, M, N = shape
        else:
            C, M, N = shape
            B = 1
        out = torch.empty((B, 1, M, N), device=x.device, dtype=torch.float32)
        BLOCK_M = 32
        BLOCK_N = 128
        grid = (B * (M // BLOCK_M) * (N // BLOCK_N),)
        _relu_gelu_max_kernel[grid](x, out, C, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
