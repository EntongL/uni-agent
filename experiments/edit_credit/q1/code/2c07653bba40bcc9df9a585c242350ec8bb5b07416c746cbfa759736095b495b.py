import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Compute the scalar product of all elements of x (single program).

    Loops over tiles of the flattened input.  Product is computed as
    exp(sum(log(x))) to stay within the available Triton reductions
    (tl.sum / tl.min / tl.max / tl.any).  If any element is exactly zero
    the product is zero, so we branch on a zero-presence flag to avoid
    log(0) = -inf.
    """
    log_sum = 0.0
    zero = 0.0
    for start in range(0, n_elements, BLOCK_SIZE):
        cur = start + tl.arange(0, BLOCK_SIZE)
        m = cur < n_elements
        vals = tl.load(x_ptr + cur, mask=m, other=1.0)
        log_sum += tl.sum(tl.log(vals), axis=0)
        zero += tl.sum((vals == 0.0).to(tl.float32), axis=0)
    if zero > 0.0:
        result = 0.0
    else:
        result = tl.exp(log_sum)
    tl.store(out_ptr, result)


def _total_elements(x: torch.Tensor) -> int:
    n = 1
    for d in x.shape:
        n *= int(d)
    return n


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = _total_elements(x)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _prod_kernel[(1,)](x, out, n, BLOCK_SIZE=1024)
        return torch.argmax(out)


def get_inputs():
    x = torch.tensor([1, 2, 3], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return []
