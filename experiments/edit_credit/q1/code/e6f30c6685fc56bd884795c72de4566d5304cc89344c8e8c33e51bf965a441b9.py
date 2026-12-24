import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(x_ptr, out_ptr, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the row of length dim
    cols = tl.arange(0, BLOCK)
    mask = cols < dim
    vals = tl.load(x_ptr + row * dim + cols, mask=mask, other=-float('inf'))
    max_val = tl.max(vals)
    # argmax: index of first occurrence of max
    # find where vals == max_val, take min index
    is_max = (vals == max_val) & mask
    # get index of first true
    idx = tl.min(tl.where(is_max, cols, dim))
    result = tl.rsqrt(idx.to(tl.float32) + 1e-10)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        rows = x.shape[0]
        dim = x.shape[1]
        out = torch.empty(rows, dtype=torch.float32, device=x.device)
        BLOCK = triton.next_power_of_2(dim)
        _argmax_rsqrt_kernel[(rows,)](x, out, dim, BLOCK=BLOCK)
        if self.keepdim:
            return out.reshape(rows, 1)
        return out
