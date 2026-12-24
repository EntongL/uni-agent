import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_fused_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Fused Triton kernel: detach-is-noop read of x, IEEE isinf via bit pattern, bool store.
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

    @torch.no_grad()
    def isinf_triton(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.reshape(-1)
        of = torch.empty(x.numel(), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(x.numel(), BLOCK_SIZE),)
        _isinf_fused_kernel[grid](xf, of, x.numel(), BLOCK_SIZE=BLOCK_SIZE)
        return of.reshape(x.shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        return self.isinf_triton(x)
