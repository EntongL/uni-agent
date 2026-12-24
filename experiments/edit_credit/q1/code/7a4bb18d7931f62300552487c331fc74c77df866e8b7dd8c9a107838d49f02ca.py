import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(x1_ptr, x2_ptr, out_ptr,
                           N, M,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    base = pid.to(tl.int64) * M
    a = tl.load(x1_ptr + base + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + base + offs, mask=mask, other=0.0)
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
        x1 = self.flatten(x1)
        x2 = self.flatten(x2)
        N, M = x1.shape
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty(N, dtype=torch.float32, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(max(M, 1))
        _flatten_cosine_kernel[(N,)](x1, x2, out, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out

    def flatten(self, x):
        x = x.reshape(x.shape[:1], -1)
        return x
