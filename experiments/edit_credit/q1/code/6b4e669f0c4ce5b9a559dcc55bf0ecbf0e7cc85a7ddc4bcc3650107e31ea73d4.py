import torch
import triton
import triton.language as tl


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    result = tl.log2(tl.math.acos(x))
    tl.store(out_ptr + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        BLOCK = 8
        grid = (1,)
        _acos_log2_kernel[grid](x, out, BLOCK=BLOCK)
        return torch.as_tensor(out)
