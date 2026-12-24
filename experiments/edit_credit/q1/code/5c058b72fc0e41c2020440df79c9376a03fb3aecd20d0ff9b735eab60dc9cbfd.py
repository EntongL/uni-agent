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
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + base + offs * D2 * D3, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(x * x)
    norm = tl.sqrt(dot)
    cos = dot / (norm * norm)
    # gelu using tanh approximation (matches PyTorch's approximate='tanh' path)
    # Actually PyTorch default gelu uses erf. Let's use the exact erf form.
    # 0.5 * x * (1 + erf(x * 0.7071067811865476))
    # Use a more precise constant: 1/sqrt(2)
    sqrt_half = 0.70710678118654752440084436210485
    gelu = 0.5 * cos * (1.0 + tl.math.erf(cos * sqrt_half))
    # elu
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
