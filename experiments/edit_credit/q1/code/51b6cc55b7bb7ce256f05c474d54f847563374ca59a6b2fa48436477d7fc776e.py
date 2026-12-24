import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(x_ptr, out_ptr, COLS: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * COLS
    vals = tl.load(base + tl.arange(0, COLS))
    max_val = tl.max(vals)
    mask = vals == max_val
    idx = tl.min(tl.where(mask, tl.arange(0, COLS), COLS))
    out_val = (idx + 1).to(vals.dtype)
    result = 1.0 / tl.sqrt(out_val + 1e-10)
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
        return out.reshape(x.shape[0], 1)
