import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.where(x == 0.0, -3.4028234663852886e38, x)
    lg = tl.log(x)
    # lg is +inf for x=+inf, -inf for x=0, finite otherwise.
    # Classify without using tl.isinf: abs(inf)=inf, abs(-inf)=inf, abs(finite)<1e300.
    isinf_b = (tl.abs(lg) >= 1.0e300)
    tl.store(out_ptr + offs, isinf_b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
