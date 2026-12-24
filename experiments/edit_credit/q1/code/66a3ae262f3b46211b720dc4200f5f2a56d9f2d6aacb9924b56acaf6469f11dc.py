import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mat_cosine_kernel(a_ptr, b_ptr, out_ptr,
                       B, C,
                       BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = (pid_b * C + pid_c * BLOCK_SIZE)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    a = tl.load(a_ptr + base + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + base + offs, mask=mask, other=0.0)
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    num = tl.sum(a * b, axis=0)
    den_a = tl.sum(a * a, axis=0)
    den_b = tl.sum(b * b, axis=0)
    tl.store(out_ptr + pid_b * 2 * C + pid_c * BLOCK_SIZE, num)
    tl.store(out_ptr + pid_b * 2 * C + C + pid_c * BLOCK_SIZE, den_a)
    tl.store(out_ptr + pid_b * 2 * C + C + C + pid_c * BLOCK_SIZE, den_b)


@triton.jit
def _finalize_kernel(work_ptr, out_ptr, B, C):
    pid_b = tl.program_id(0)
    num = 0.0
    da = 0.0
    db = 0.0
    for c in tl.range(0, C):
        num += tl.load(work_ptr + pid_b * 2 * C + c)
        da += tl.load(work_ptr + pid_b * 2 * C + C + c)
        db += tl.load(work_ptr + pid_b * 2 * C + C + C + c)
    val = num / tl.sqrt(tl.maximum(da * db, 1e-12))
    tl.store(out_ptr + pid_b, val)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        x1 = x1.view(B, C * H * W)
        x2 = x2.view(B, C * H * W)
        D = C * H * W
        device = x1.device
        out = torch.empty(B, dtype=torch.float32, device=device)
        work = torch.empty(2 * B * D, dtype=torch.float32, device=device)
        BLOCK = 128
        _mat_cosine_kernel[(B, D // BLOCK)](x1, x2, work, B, D, BLOCK_SIZE=BLOCK)
        _finalize_kernel[(B,)](work, out, B, D)
        return out
