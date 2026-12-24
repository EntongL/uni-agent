import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # Compute sum of (x - y)^2 over all elements
    diff_sum = tl.zeros((), dtype=tl.float32)
    for off in range(0, n_elements, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        y = tl.load(y_ptr + idx, mask=mask, other=0.0)
        diff = x - y
        diff_sum += tl.sum(diff * diff)
    distance = tl.sqrt(diff_sum)
    # torch.sinc(x) = sin(pi * x) / (pi * x), with sinc(0) = 1
    pi = 3.141592653589793
    result = tl.sin(pi * distance) / (pi * distance)
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        _dist_sinc_kernel[(1,)](x, y, out, n_elements, BLOCK=4096)
        return out
