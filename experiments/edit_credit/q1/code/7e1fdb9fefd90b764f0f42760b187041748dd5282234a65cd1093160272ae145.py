import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(x_ptr, idx_ptr, out_ptr,
                      B, STRIDE, HALF, I,
                      BLOCK_B: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_k = tl.arange(0, BLOCK_K)
    idx = tl.load(idx_ptr + offs_k)

    mask_b = offs_b < B
    mask_k = offs_k < I

    x1 = tl.load(x_ptr + offs_b[:, None] * STRIDE + offs_k[None, :],
                 mask=(mask_b[:, None] & mask_k[None, :]), other=0.0)
    x2 = tl.load(x_ptr + offs_b[:, None] * STRIDE + HALF + offs_k[None, :],
                 mask=(mask_b[:, None] & mask_k[None, :]), other=0.0)
    val = x1 * tl.sigmoid(x2)

    outb = out_ptr + offs_b[:, None] * I + idx[None, :]
    tl.store(outb, val, mask=(mask_b[:, None] & mask_k[None, :]))


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = torch.tensor(range(index_size), dtype=torch.long, requires_grad=False)

    def forward(self, x):
        B, STRIDE = x.shape
        HALF = STRIDE // 2
        I = self.index_size
        out = torch.empty((B, I), dtype=x.dtype, device=x.device)
        idx = self.index.to(device=x.device)

        BLOCK_B = 8
        BLOCK_K = max(16, triton.next_power_of_2(I))
        grid = ((B + BLOCK_B - 1) // BLOCK_B,)
        _glu_index_kernel[grid](x, idx, out, B, STRIDE, HALF, I,
                                BLOCK_B=BLOCK_B, BLOCK_K=BLOCK_K)
        return out
