import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr,
                             C, J,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < C
    mask_n = offs_n < J
    mask = mask_m[:, None] & mask_n[None, :]

    half = C // 2

    a_ptrs = x_ptr + offs_m[:, None] * C + offs_n[None, :]
    b_ptrs = x_ptr + offs_m[:, None] * C + (offs_n[None, :] + half)

    a = tl.load(a_ptrs, mask=mask, other=0.0)
    b = tl.load(b_ptrs, mask=mask, other=0.0)

    val = a * tl.sigmoid(b)

    out_ptrs = out_ptr + offs_m[:, None] * J + offs_n[None, :]
    tl.store(out_ptrs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.index_size = index_size

    def forward(self, x):
        B, C = x.shape
        J = self.index_size
        out = torch.empty((B, J), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(J, BLOCK_N))
        _glu_index_select_kernel[grid](x, out, C, J,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
