import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Exact IEEE bit-pattern test; independent of fast-math folding.
    xbits = x.to(tl.int32, bitcast=True)
    isinf = (xbits == 0x7F800000) | (xbits == 0xFF800000)
    tl.store(out_ptr + offsets, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        xf = x.reshape(-1)
        of = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_kernel[grid](xf, of, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return of.reshape(x.shape)
