import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Compute the scalar product of all elements of x (single program).

    Loops over tiles of the flattened input, accumulating the product.
    """
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    acc = tl.full((), 1.0, dtype=tl.float32)
    for start in range(0, n_elements, BLOCK_SIZE):
        cur = start + tl.arange(0, BLOCK_SIZE)
        m = cur < n_elements
        vals = tl.load(x_ptr + cur, mask=m, other=1.0)
        acc = acc * tl.prod(vals, axis=0)
    tl.store(out_ptr, acc)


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
