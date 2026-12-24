import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_gelu_elu_kernel(x_ptr, out_ptr, D0, D2, D3, N, BLOCK: tl.constexpr):
    # Each program handles one output element at (i0, i2, i3).
    # Reduce over dim=1 (size N) of the input.
    idx = tl.program_id(0)
    i3 = idx % D3
    i2 = (idx // D3) % D2
    i0 = idx // (D3 * D2)
    # input layout: [D0, N, D2, D3]; element (i0, n, i2, i3) at
    # offset i0*N*D2*D3 + n*D2*D3 + i2*D3 + i3
    base = i0 * N * D2 * D3 + i2 * D3 + i3
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + base + offs * D2 * D3, mask=mask, other=0.0)
    dot = tl.sum(x * x)
    norm = tl.sqrt(dot)
    cos = dot / (norm * norm + 1e-12)
    gelu = 0.5 * cos * (1.0 + tl.math.erf(cos * 0.7071067811865476))
    out = tl.where(gelu > 0, gelu, 1.0 * (tl.exp(gelu) - 1.0))
    # output layout: [D0, D2, D3]
    tl.store(out_ptr + i0 * D2 * D3 + i2 * D3 + i3, out)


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
