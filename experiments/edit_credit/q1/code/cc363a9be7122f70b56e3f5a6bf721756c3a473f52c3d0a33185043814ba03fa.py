import torch
import triton
import triton.language as tl


@triton.jit
def _sin_f64_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
    """Compute y = sin(x) with full double precision (matches torch.sin on int64)."""
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs).to(tl.float64)
    y = tl.sin(x)
    tl.store(y_ptr + offs, y.to(tl.float32))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        idx = torch.argsort(x, dim=self.input_size)
        N = idx.numel()
        BLOCK_SIZE = triton.next_power_of_2(N)
        out = torch.empty_like(idx, dtype=torch.float32)
        _sin_f64_kernel[(1,)](idx, out, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1]
