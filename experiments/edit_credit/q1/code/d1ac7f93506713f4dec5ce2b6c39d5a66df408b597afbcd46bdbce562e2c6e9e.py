import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_logical_or_kernel(x_ptr, y_ptr, out_ptr, I, J, K):
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)
    x = tl.load(x_ptr + i * J + j)
    y = tl.load(y_ptr + i * K + k)
    result = x * y
    # logical_or(result, result) == (result != 0); keep input (int64) dtype
    out = tl.where(result != 0, 1, 0).to(result.dtype)
    tl.store(out_ptr + (i * K + k) * J + j, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        I, J = x.shape
        K = y.shape[1]
        out = torch.empty((I, J, K), dtype=x.dtype, device=x.device)
        grid = (I, J, K)
        _einsum_logical_or_kernel[grid](x, y, out, I, J, K)
        return [out]
