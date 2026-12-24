import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # torch.log maps 0 -> -inf, +inf -> +inf, x<0 -> nan, x>0 -> finite.
    # tl.math.log preserves those infinities, so tl.isinf(log(x)) is True
    # exactly where torch.isinf(torch.log(x)) is True (x == 0 or x == +inf).
    lx = tl.math.log(x)
    isinf = tl.isinf(lx)
    tl.store(OUT + offs, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
