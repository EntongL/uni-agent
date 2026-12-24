import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mat_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    e = tl.exp(vals) - 1.0
    row = offs // N
    col = offs % N
    tl.store(out_ptr + offs, e[row] * e[col], mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty(n * n, device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = ((n * n + BLOCK - 1) // BLOCK,)
        _diag_mat_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
