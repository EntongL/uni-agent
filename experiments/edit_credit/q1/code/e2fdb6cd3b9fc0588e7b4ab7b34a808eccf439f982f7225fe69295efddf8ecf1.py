import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr, out_ptr,
    multiplier,
    repeat_times,
    input_size,
    M, N, K,
    BLOCK_SIZE: tl.constexpr,
):
    # x has shape (M, N, K).  out has shape (M, N, K * repeat_times).
    # out[m, n, k] = x[m, n, k // repeat_times] * multiplier
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N * (K * repeat_times)
    mask = offs < total

    # Decompose the flat output index into (m, n, k).
    k = offs % (K * repeat_times)
    mn = offs // (K * repeat_times)
    n = mn % N
    m = mn // N

    # Source index in the last dim of x.
    src_k = k // repeat_times
    src_flat = (m * N + n) * K + src_k

    val = tl.load(x_ptr + src_flat, mask=mask)
    val = val * multiplier
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super().__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        M, N, K = x.shape
        repeat_times = self.repeat_times
        multiplier = self.multiplier
        input_size = self.input_size

        out = torch.empty((M, N, K * repeat_times), dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_repeat_interleave_kernel[grid](
            x, out,
            multiplier,
            repeat_times,
            input_size,
            M, N, K,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
