import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    x = tl.acos(x)

    triu_mask = offs_m[:, None] <= offs_n[None, :]
    out = tl.where(triu_mask, x, 0.0)

    tl.store(ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape[-2], x.shape[-1]
        # handle possible batch dims by flattening to 2D
        orig_shape = x.shape
        if x.dim() == 2:
            x2 = x
            out2 = out
        else:
            x2 = x.reshape(-1, N)
            out2 = out.reshape(-1, N)
        M2 = x2.shape[0]

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M2, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _acos_triu_kernel[grid](x2, out2, M2, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out2.view(orig_shape)
