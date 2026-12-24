import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr,
                        M, N, eps,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N

    total_dot = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    total_s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    total_s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for off in tl.range(0, N, BLOCK_SIZE):
        col = off + tl.arange(0, BLOCK_SIZE)
        mask = col < N
        a = tl.load(base1 + col, mask=mask, other=0.0)
        b = tl.load(base2 + col, mask=mask, other=0.0)
        total_dot += a * b
        total_s1 += a * a
        total_s2 += b * b

    dot = tl.sum(total_dot)
    norm = tl.sqrt(tl.sum(total_s1) * tl.sum(total_s2))
    sim = dot / (norm + eps)
    val = tl.maximum(sim, 0.0)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M = x1.shape[0]
        N = x1.shape[1]
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        eps = 1e-8
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cosine_relu_kernel[(M,)](x1, x2, out, M, N, eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
