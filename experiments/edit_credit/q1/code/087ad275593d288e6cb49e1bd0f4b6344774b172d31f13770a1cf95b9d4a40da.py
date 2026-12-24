import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, C, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # x shape: [B, C, M, N]; out shape: [B, 1, M, N]
    # out[b, 0, m, n] = max_c gelu(relu(x[b, c, m, n]))
    b = tl.program_id(0)
    m0 = tl.program_id(1)
    n0 = tl.program_id(2)

    m = m0 * BM + tl.arange(0, BM)
    n = n0 * BN + tl.arange(0, BN)
    m_mask = m < M
    n_mask = n < N
    mask = m_mask[:, None] & n_mask[None, :]

    result = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for c in range(C):
        offs = ((b * C + c) * M + m)[:, None] * N + n[None, :]
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        v = tl.maximum(v, 0.0)
        # gelu (tanh approximation)
        inner = 0.7978845608028654 * (v + 0.044715 * v * v * v)
        g = 0.5 * v * (1.0 + tl.math.tanh(inner))
        result = tl.maximum(result, g)

    out_offs = (b * M + m)[:, None] * N + n[None, :]
    tl.store(out_ptr + out_offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        B, C, M, N = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((B, 1, M, N), dtype=x.dtype, device=x.device)
        BM = 32
        BN = 32
        grid = (B, (M + BM - 1) // BM, (N + BN - 1) // BN)
        _relu_gelu_max_kernel[grid](x, out, C, M, N, BM=BM, BN=BN)
        return out
