import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, n_elements):
    # Compute sum of (x - y)^2 over all elements
    diff = tl.load(x_ptr + tl.arange(0, 1024)).to(tl.float32) - \
           tl.load(y_ptr + tl.arange(0, 1024)).to(tl.float32)
    # Full reduce in one shot since 64*128 = 8192 elements
    # Use a loop to accumulate
    total = tl.zeros((), dtype=tl.float32)
    for off in range(0, n_elements, 1024):
        d = tl.load(x_ptr + off + tl.arange(0, 1024)).to(tl.float32) - \
            tl.load(y_ptr + off + tl.arange(0, 1024)).to(tl.float32)
        total += tl.sum(d * d)
    distance = tl.sqrt(total)
    # torch.sinc(x) = sin(pi*x) / (pi*x), with sinc(0) = 1
    result = tl.sin(3.141592653589793 * distance) / (3.141592653589793 * distance)
    tl.store(out_ptr, result)


def _dist_sinc(x, y):
    out = torch.empty((), device=x.device, dtype=torch.float32)
    n_elements = x.numel()
    _dist_sinc_kernel[(1,)](x, y, out, n_elements)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return _dist_sinc(x, y)
