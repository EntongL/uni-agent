import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.exp(x) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            diag = x.contiguous()
        else:
            diag = torch.diagonal(x, offset=0, dim1=0, dim2=1).contiguous()
        n = diag.shape[0]
        out = torch.empty(n, device=diag.device, dtype=diag.dtype)
        BLOCK = 32
        grid = (1,)
        _expm1_diag_kernel[grid](diag, out, n, BLOCK=BLOCK)
        return out
