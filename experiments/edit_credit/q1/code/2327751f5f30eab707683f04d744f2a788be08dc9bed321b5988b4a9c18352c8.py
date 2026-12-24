import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_diag_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # X is the squeezed 2-D tensor (N, N) viewed with row stride = N.
    # OUT is the 1-D diagonal of length N.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs * (N + 1), mask=mask)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        n = x.size(0)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(n))
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _squeeze_diag_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
