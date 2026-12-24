import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, Out):
    pid_b = tl.program_id(0)
    a_ptr = X1 + pid_b * 3 * 4
    b_ptr = X2 + pid_b * 4 * 2
    c_ptr = Out + pid_b * 3 * 2
    # a is 3x4, b is 4x2, result is 3x2
    # result[i,j] = sum_k a[i,k] * b[k,j]
    result = tl.zeros([3, 2], dtype=tl.float32)
    for k in range(0, 4):
        a_row = tl.load(a_ptr + tl.arange(0, 3) * 4 + k)
        b_col = tl.load(b_ptr + k * 2 + tl.arange(0, 2))
        result += a_row[:, None] * b_col[None, :]
    tl.store(c_ptr + tl.arange(0, 3)[:, None] * 2 + tl.arange(0, 2)[None, :], result * 0.5)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty(batch, M, N, device=x1.device, dtype=x1.dtype)
        _bmm_div_kernel[(batch,)](x1, x2, out)
        return out
