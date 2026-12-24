import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(x_ptr, out_ptr, cols: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * cols
    vals = tl.load(base + tl.arange(0, cols))
    idx = tl.argmax(vals, 0)
    # Hypothesis: on Ascend, argmax returns 1-based index
    result = tl.math.rsqrt(idx.to(tl.float32) + 1e-10)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows, cols = x.shape
        out = torch.empty(rows, 1, device=x.device, dtype=x.dtype)
        _argmax_rsqrt_kernel[(rows,)](x, out, cols)
        return out
