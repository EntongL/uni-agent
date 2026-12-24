import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_diag_kernel(x_ptr, t1_ptr, t2_ptr, t3_ptr, out_ptr, N,
                     BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_i = offs_i < N
    mask_j = offs_j < N
    x = tl.load(x_ptr + offs_i, mask=mask_i, other=0.0)
    t1 = tl.load(t1_ptr + offs_i, mask=mask_i, other=0.0)
    t2 = tl.load(t2_ptr + offs_j, mask=mask_j, other=0.0)
    t3 = tl.load(t3_ptr + offs_j, mask=mask_j, other=0.0)
    c = t2 + t3
    d = x + t1
    result = c[None, :] + tl.where(offs_i[:, None] == offs_j[None, :],
                                   d[:, None], 0.0)
    tl.store(out_ptr + offs_i[:, None] * N + offs_j[None, :], result,
             mask=mask_i[:, None] & mask_j[None, :])


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2, shape3):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))
        self.tensor3 = nn.Parameter(torch.randn(shape3))

    def forward(self, x):
        N = x.shape[0]
        out = torch.empty((N, N), dtype=x.dtype, device=x.device)
        BLOCK_I = 16
        BLOCK_J = 16
        grid = (triton.cdiv(N, BLOCK_I), triton.cdiv(N, BLOCK_J))
        _add_diag_kernel[grid](
            x, self.tensor1, self.tensor2, self.tensor3, out, N,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J
        )
        return out
