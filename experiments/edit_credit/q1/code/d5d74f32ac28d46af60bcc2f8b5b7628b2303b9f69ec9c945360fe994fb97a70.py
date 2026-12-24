import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mat_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.exp(tl.load(x_ptr + row)) - 1.0
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(out_ptr + row * N + offs, d, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty(n * n, device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (n, (n + BLOCK - 1) // BLOCK)
        _diag_mat_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
