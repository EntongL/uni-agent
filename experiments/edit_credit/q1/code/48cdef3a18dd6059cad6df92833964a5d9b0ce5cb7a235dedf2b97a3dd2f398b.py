import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, out_ptr,
                      N, split_size,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < N
    x_ptrs = x_ptr + offs_m[:, None] * N + pid_c * split_size + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)

    # uniform random in [0,1) per element, matching torch.rand_like
    r = tl.rand(x_ptrs, 1)
    diff = tl.abs(x - r)
    beta = 1.0
    smooth = tl.where(diff < beta, 0.5 * diff * diff, diff - 0.5 * beta)
    s = tl.sum(smooth)

    tl.atomic_add(out_ptr + pid_c, s)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        M, N = x.shape
        split_size = self.split_size
        n_chunks = N // split_size
        total_per_chunk = M * split_size

        out = torch.zeros(n_chunks, device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M), n_chunks)
        _smooth_l1_kernel[grid](x, out, N, split_size,
                                BLOCK_M=BLOCK_M, BLOCK_N=split_size)

        out = out / total_per_chunk
        return out
