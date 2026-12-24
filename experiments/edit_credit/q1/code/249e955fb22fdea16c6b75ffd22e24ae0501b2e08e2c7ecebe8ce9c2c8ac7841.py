import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as ld


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # y = log2(acos(x)); ld.acos is the libdevice acos (no tl.acos in this build).
    y = tl.log2(ld.acos(x))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_log2_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
