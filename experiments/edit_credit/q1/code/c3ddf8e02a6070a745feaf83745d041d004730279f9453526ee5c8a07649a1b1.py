import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(x_ptr, out_ptr, cols, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    vals = tl.load(x_ptr + i * cols + i, mask=mask)
    result = vals == float('-inf')
    tl.store(out_ptr + i, result.to(out_ptr.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        rows, cols = x.shape
        n = min(rows, cols)
        out = torch.empty(n, dtype=torch.bool, device=x.device)
        _isneginf_diag_kernel[(1,)](x, out, cols, n, BLOCK=triton.next_power_of_2(n))
        return out
