import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs * (M + 1), mask=mask)
    y = tl.exp(x) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() == 1:
            n = x.numel()
            out = torch.empty_like(x)
            BLOCK = 128
            grid = (triton.cdiv(n, BLOCK),)
            _expm1_diag_kernel[grid](x, out, 0, n, BLOCK=BLOCK)
            return out
        m, n = x.shape
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _expm1_diag_kernel[grid](x, out, m, n, BLOCK=BLOCK)
        return out
