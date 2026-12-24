import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, S, N, BLOCK: tl.constexpr):
    # X shape: [B, C, S, N]; max over C -> out [B, 1, S, N]
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    b = pid // S
    s = pid % S
    base = b * C * S * N + s * N
    m = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
    for c in range(C):
        v = tl.load(X + base + c * S * N + cols, mask=mask, other=0.0)
        v = tl.maximum(v, 0.0)
        # gelu tanh approximation (matches F.gelu default)
        inner = 0.7978845608028654 * (v + 0.044715 * v * v * v)
        v = v * 0.5 * (1.0 + tl.math.tanh(inner))
        m = tl.maximum(m, v)
    tl.store(Out + pid * N + cols, m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        B, C, S, N = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((B, 1, S, N), device=x.device, dtype=x.dtype)
        BLOCK = max(N, 128)
        _relu_gelu_max_kernel[(B * S,)](x, out, C, S, N, BLOCK=BLOCK)
        return out
