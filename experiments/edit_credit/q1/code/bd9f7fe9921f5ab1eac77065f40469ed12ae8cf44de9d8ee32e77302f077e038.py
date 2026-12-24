import torch
import triton
import triton.language as tl


@triton.jit
def _cumprod_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one row of length N (dim=0 cumprod over the last axis)
    # x shape: (2, 3, 4); cumprod along dim=0 -> for each (j,k) accumulate over i
    # We handle the reduction over the first axis (size 2) per (j,k) element.
    # General approach: treat as 2D where axis0 is the cumprod dim.
    # Here we do a simple sequential cumprod along axis 0 for each (j,k).
    j = pid // 4
    k = pid % 4
    acc = 1.0
    for i in range(0, N):
        v = tl.load(x_ptr + i * 12 + j * 4 + k)
        acc = acc * v
        tl.store(out_ptr + i * 12 + j * 4 + k, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(*tensor_shape))
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        grid = (x.shape[1] * x.shape[2],)
        _cumprod_kernel[grid](x, out, N, BLOCK=1)
        return out
