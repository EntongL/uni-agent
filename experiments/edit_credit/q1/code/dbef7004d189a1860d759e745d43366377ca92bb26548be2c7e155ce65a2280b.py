import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < n_elements
    vals = tl.load(x_ptr + idx, mask=mask, other=0)
    logv = tl.log(vals)
    result = tl.cumsum(logv, 0)
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        out = torch.empty_like(x)
        block = triton.next_power_of_2(n)
        if block < 16:
            block = 16
        _log_cumsum_kernel[(1,)](x, out, n, BLOCK_SIZE=block)
        return out
