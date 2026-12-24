import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, n_elements):
    # Compute sum of (x - y)^2 over all elements, then sinc of the distance
    # sinc(d) = sin(pi*d) / (pi*d), with sinc(0) = 1
    diff = tl.load(x_ptr + tl.arange(0, n_elements)) - tl.load(y_ptr + tl.arange(0, n_elements))
    sq_sum = tl.sum(diff * diff)
    distance = tl.sqrt(sq_sum)
    pi = 3.141592653589793
    # sinc(distance) = sin(pi * distance) / (pi * distance)
    result = tl.sin(pi * distance) / (pi * distance)
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        _dist_sinc_kernel[(1,)](x, y, out, n_elements)
        return out
