import torch
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(x_ptr, out_ptr,
                                    total,
                                    M, K, R,
                                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    d0 = offs // (M * K)
    r = (offs % (M * K)) // K
    m = (offs % (M * K)) % K
    src_row = d0 // R
    src_off = src_row * (M * K) + r * K + m
    val = tl.load(x_ptr + src_off, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        shape = x.shape
        if len(shape) == 1:
            D = shape[0]
            M = D
            K = 1
            out = torch.empty((D * R,), dtype=x.dtype, device=x.device)
            total = D * R
        else:
            D = shape[0]
            M = shape[1]
            K = x.numel() // (D * M)
            out = torch.empty((D * R,) + shape[1:], dtype=x.dtype, device=x.device)
            total = x.numel() * R
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clone_repeat_interleave_kernel[grid](
            x, out, total, M, K, R, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
