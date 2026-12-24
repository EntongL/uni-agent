import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask)
    result = tl.exp(vals) - 1.0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        grid = (n // BLOCK + 1,)
        _expm1_diag_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
