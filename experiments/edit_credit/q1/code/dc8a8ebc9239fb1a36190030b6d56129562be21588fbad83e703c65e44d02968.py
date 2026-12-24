import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_scalar_kernel(x_ptr, y_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, n_elem, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_elem
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0)
        yv = tl.load(y_ptr + idx, mask=mask, other=0.0)
        diff = xv - yv
        acc += diff * diff
    total = tl.sum(acc)
    distance = tl.sqrt(total)
    # sinc(x) = sin(pi x) / (pi x), with sinc(0) = 1
    sinc_val = tl.sin(3.141592653589793 * distance) / (3.141592653589793 * distance)
    tl.store(out_ptr, sinc_val)


def _grid(meta_args):
    return (1,)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        n_elem = x.numel()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _sinc_scalar_kernel[_grid](x, y, out, n_elem, BLOCK_SIZE=1024)
        return out
