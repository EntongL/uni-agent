import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_clamp_min_kernel(x_ptr, mv_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    mvec = tl.load(mv_ptr + offs, mask=mask)
    y = libdevice.acos(x)
    y = tl.maximum(y, mvec)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim=None, min_value=None):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value
        self._min_value = float(min_value) if min_value is not None else -1.0

    def forward(self, x, min_value=None):
        if min_value is not None:
            mv = float(min_value)
        elif self.min_value is not None:
            mv = float(self.min_value)
        else:
            mv = self._min_value
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        mv_tensor = torch.full((N,), mv, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, mv_tensor, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
