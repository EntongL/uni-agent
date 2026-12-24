import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, B, C, D, L, BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_l = tl.program_id(2)

    offs_c = tl.arange(0, BLOCK_C)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    x_ptrs = x_ptr + pid_b * C * D * L + pid_d * L + offs_c[:, None] * L + offs_l[None, :]

    mask_c = offs_c[:, None] < C
    mask_l = offs_l[None, :] < L
    mask = mask_c & mask_l

    x = tl.load(x_ptrs, mask=mask, other=float("-inf"))

    m = tl.max(x, axis=0)  # [BLOCK_L]
    m = tl.maximum(m, 1e-30)

    log2m = tl.math.log2(m)

    out_ptrs = out_ptr + pid_b * D * L + pid_d * L + offs_l
    out_mask = offs_l < L
    tl.store(out_ptrs, log2m, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, D, L = x.shape
        out = torch.empty((B, 1, D, L), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_L = 16

        grid = (B, D, triton.cdiv(L, BLOCK_L))
        _max_log2_kernel[grid](x, out, B, C, D, L, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L)
        return out
