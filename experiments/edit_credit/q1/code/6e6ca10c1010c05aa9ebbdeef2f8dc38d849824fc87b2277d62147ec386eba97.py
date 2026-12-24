import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(x1_ptr, x2_ptr, out_ptr,
                           N, M, S1, S2, S3, S4,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (S1 * S2)
    r = pid % (S1 * S2)
    s1 = r // S2
    s2 = r % S2

    base1 = (n * S1 + s1) * S2 * S3 * S4
    base2 = (n * S1 + s1) * S2 * S3 * S4

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    a = tl.load(x1_ptr + base1 + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + base2 + offs, mask=mask, other=0.0)
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    num = tl.sum(a * b, axis=0)
    den = tl.sqrt(tl.sum(a * a, axis=0) * tl.sum(b * b, axis=0))
    val = num / tl.maximum(den, 1e-12)
    tl.store(out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        S1, S2, S3, S4 = x1.shape
        N = S1 * S2
        M = S3 * S4
        out = torch.empty(N, dtype=torch.float32, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(max(M, 1))
        _flatten_cosine_kernel[(N,)](x1, x2, out, N, M, S1, S2, S3, S4,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out
