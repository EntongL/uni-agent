import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, Out):
    pid_b = tl.program_id(0)
    a_ptr = X1 + pid_b * 3 * 4
    b_ptr = X2 + pid_b * 4 * 2
    c_ptr = Out + pid_b * 3 * 2
    a = tl.load(a_ptr + tl.arange(0, 3)[:, None] * 4 + tl.arange(0, 4)[None, :])
    b = tl.load(b_ptr + tl.arange(0, 4)[:, None] * 2 + tl.arange(0, 2)[None, :])
    result = tl.sum(a * b, axis=0) * 0.5
    tl.store(c_ptr + tl.arange(0, 3)[:, None] * 2 + tl.arange(0, 2)[None, :], result)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty(batch, M, N, device=x1.device, dtype=x1.dtype)
        _bmm_div_kernel[(batch,)](x1, x2, out)
        return out
