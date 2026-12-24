import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_gelu_elu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    dot = tl.sum(x * x)
    norm = tl.sqrt(dot)
    cos = dot / (norm * norm + 1e-12)
    # gelu (erf form)
    gelu = 0.5 * cos * (1.0 + tl.math.erf(cos * 0.7071067811865476))
    # elu
    out = tl.where(gelu > 0, gelu, 1.0 * (tl.exp(gelu) - 1.0))
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[-1]
        flat = x.reshape(-1, N)
        out = torch.empty(flat.shape[0], dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _cosine_gelu_elu_kernel[(flat.shape[0],)](flat, out, N, BLOCK=BLOCK)
        return out.reshape(shape[:-1])
