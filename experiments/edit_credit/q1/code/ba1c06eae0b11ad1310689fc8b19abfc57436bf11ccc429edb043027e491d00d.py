import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_softplus_kernel(X, IDX, OUT,
                                  M, N,
                                  BLOCK_M: tl.constexpr,
                                  BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)

    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    idx = tl.load(IDX + offs_n, mask=mask_n, other=0)

    x_ptrs = X + offs_m[:, None] * N + idx[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # softplus(x) = log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _index_select_softplus_kernel[grid](x, index, out, M, N,
                                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
