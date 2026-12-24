import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_fused_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Fused Triton kernel: detach is a no-op read of x, IEEE isinf via exact bit
    # pattern, bool store. tl.load / tl.store / tl.program_id / tl.arange / tl.constexpr.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xbits = x.to(tl.int32, bitcast=True)
    isinf = (xbits == 0x7F800000) | (xbits == 0xFF800000)
    tl.store(out_ptr + offsets, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if numel == 0:
            return out
        xf = x.reshape(-1)
        of = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _isinf_fused_kernel[grid](xf, of, numel, BLOCK_SIZE=BLOCK_SIZE)
        return of.reshape(x.shape)
