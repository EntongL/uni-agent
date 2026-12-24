import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, n, stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs * stride, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.exp(v) - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() >= 2:
            n = x.shape[0]
            stride = x.shape[1] + 1
        else:
            n = x.numel()
            stride = 1
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(n, 256),)
        _expm1_diag_kernel[grid](x, out, n, stride, BLOCK=256)
        return out
