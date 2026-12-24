import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.exp(x) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        flat = torch.empty(n, device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (1,)
        _expm1_kernel[grid](x, flat, n, BLOCK=BLOCK)
        reshaped = flat.reshape(x.shape)
        return torch.diag(reshaped)
