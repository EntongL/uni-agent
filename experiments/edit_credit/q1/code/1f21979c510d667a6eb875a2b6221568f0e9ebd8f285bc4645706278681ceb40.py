import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr, out_ptr,
    multiplier,
    repeat_times,
    M, N, K,
    BLOCK_SIZE: tl.constexpr,
):
    # x has shape (M, N, K).  repeat_interleave along dim=1 (the N dim) by
    # repeat_times gives out shape (M, N * repeat_times, K).
    # out[m, n, k] = x[m, n // repeat_times, k] * multiplier
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * (N * repeat_times) * K
    mask = offs < total

    # Decompose the flat output index into (m, n, k).
    k = offs % K
    mn = offs // K
    n = mn % (N * repeat_times)
    m = mn // (N * repeat_times)

    # Source index in the N dim of x.
    src_n = n // repeat_times
    src_flat = (m * N + src_n) * K + k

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

        # repeat_interleave along dim=input_size (==1 here) by repeat_times.
        out_shape = list(x.shape)
        out_shape[input_size] = out_shape[input_size] * repeat_times
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_repeat_interleave_kernel[grid](
            x, out,
            multiplier,
            repeat_times,
            M, N, K,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
