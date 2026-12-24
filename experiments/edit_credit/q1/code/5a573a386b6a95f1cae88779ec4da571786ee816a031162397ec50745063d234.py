import torch
import triton
import triton.language as tl


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = atan2(sqrt(1 - x^2), x)
    one_minus_x2 = tl.maximum(1.0 - x * x, 0.0)
    acos_x = tl.atan2(tl.sqrt(one_minus_x2), x)
    result = tl.log2(acos_x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _acos_log2_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
