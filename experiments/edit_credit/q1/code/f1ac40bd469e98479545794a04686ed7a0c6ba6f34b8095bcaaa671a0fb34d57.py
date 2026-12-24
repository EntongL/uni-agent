import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x1 = tl.load(x1_ptr + row * N + offs).to(tl.float32)
    x2 = tl.load(x2_ptr + row * N + offs).to(tl.float32)
    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))
    denom = n1 * n2
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    res = tl.maximum(sim, 0.0)
    tl.store(out_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        out = torch.empty((M,), device=x1.device, dtype=torch.float32)
        _cosine_relu_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x1 = torch.randn(32, 128)
    x2 = torch.randn(32, 128)
    return [x1, x2]


def get_init_inputs():
    return []
