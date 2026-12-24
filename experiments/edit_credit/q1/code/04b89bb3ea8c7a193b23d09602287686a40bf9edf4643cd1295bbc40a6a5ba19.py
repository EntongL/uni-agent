import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr,
                        M, K,
                        BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K

    base1 = x1_ptr + row * K
    base2 = x2_ptr + row * K

    x1 = tl.load(base1 + offs_k, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base2 + offs_k, mask=mask, other=0.0).to(tl.float32)

    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))

    denom = n1 * n2
    sim = dot / tl.maximum(denom, 1e-12)
    sim = tl.maximum(sim, 0.0)

    tl.store(out_ptr + row, sim)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, K = x1.shape
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)

        BLOCK_K = triton.next_power_of_2(K)
        _cosine_relu_kernel[(M,)](x1, x2, out, M, K, BLOCK_K=BLOCK_K)
        return out
