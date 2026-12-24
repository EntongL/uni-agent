import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs * (N + 1), mask=mask)
    y = tl.exp(x) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() == 1:
            n = x.numel()
            out = torch.empty(n, dtype=x.dtype, device=x.device)
            BLOCK = max(16, triton.next_power_of_2(n))
            _expm1_diag_kernel[(1,)](x, out, 1, BLOCK=BLOCK)
            return out
        n = x.shape[0]
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        _expm1_diag_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
