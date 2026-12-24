import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, B, C, D, L, R,
                     BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    P = tl.num_programs(0)

    offs_c = tl.arange(0, BLOCK_C)
    offs_l = tl.arange(0, BLOCK_L)
    mask_c = offs_c < C
    mask_l = offs_l < L
    load_mask = mask_c[:, None] & mask_l[None, :]

    base = x_ptr + offs_c[:, None] * L + offs_l[None, :]

    for r in range(pid, R, P):
        rB = r // (D * L)
        rd = r % (D * L)
        rD = rd // L
        rL = rd % L

        ptrs = base + (rB * C * D * L + rD * L + rL)
        x = tl.load(ptrs, mask=load_mask, other=float("-inf"))

        m = tl.max(x, axis=0)  # [BLOCK_L]
        m = tl.maximum(m, 1e-30)
        log2m = tl.math.log2(m)

        out_ptrs = out_ptr + rB * D * L + rD * L + rL + offs_l
        tl.store(out_ptrs, log2m, mask=mask_l)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, D, L = x.shape
        out = torch.empty((B, 1, D, L), device=x.device, dtype=x.dtype)

        R = B * D * L
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_L = 128
        grid = (256,)

        _max_log2_kernel[grid](x, out, B, C, D, L, R,
                               BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L)
        return out
