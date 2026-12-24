import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.log(x)
    result = tl.cumsum(y, axis=0)
    tl.store(out_ptr + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        if n <= 16:
            _log_cumsum_kernel[(1,)](x, out, BLOCK=16)
        elif n <= 32:
            _log_cumsum_kernel[(1,)](x, out, BLOCK=32)
        elif n <= 64:
            _log_cumsum_kernel[(1,)](x, out, BLOCK=64)
        elif n <= 128:
            _log_cumsum_kernel[(1,)](x, out, BLOCK=128)
        else:
            _log_cumsum_kernel[(1,)](x, out, BLOCK=256)
        return out
