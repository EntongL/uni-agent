import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_gelu_elu_kernel(x_ptr, out_ptr, D0, D2, D3, N, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    i3 = idx % D3
    i2 = (idx // D3) % D2
    i0 = idx // (D3 * D2)
    base = i0 * N * D2 * D3 + i2 * D3 + i3
    stride = D2 * D3
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + base + offs * stride, mask=mask, other=0.0)
    # cosine_similarity(x, x, dim=1) = dot / (norm * norm)
    dot = tl.sum(x * x)
    norm = tl.sqrt(dot)
    cos = dot / (norm * norm)
    # gelu tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654
    inner = c * (cos + 0.044715 * cos * cos * cos)
    gelu = 0.5 * cos * (1.0 + tl.math.tanh(inner))
    # elu: x if x > 0 else exp(x) - 1
    out = tl.where(gelu > 0, gelu, tl.exp(gelu) - 1.0)
    tl.store(out_ptr + i0 * D2 * D3 + i2 * D3 + i3, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, N, D2, D3 = x.shape
        out = torch.empty((D0, D2, D3), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        grid = (D0 * D2 * D3,)
        _cosine_gelu_elu_kernel[grid](x, out, D0, D2, D3, N, BLOCK=BLOCK)
        return out
