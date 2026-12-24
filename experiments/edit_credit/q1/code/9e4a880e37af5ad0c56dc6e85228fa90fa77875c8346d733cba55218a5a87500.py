import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, B, C, D, L, R,
                     BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr):
    num_programs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)
    offs_l = tl.arange(0, BLOCK_L)
    mask_c = offs_c < C
    mask_l = offs_l < L
    load_mask = mask_c[:, None] & mask_l[None, :]

    # Each program handles one contiguous tile of L columns; loop over
    # tiles with a fixed grid so the grid never exceeds the device limit.
    for tile in tl.range(pid0, R, num_programs):
        rB = tile // (D * L)
        rd = tile % (D * L)
        rD = rd // L
        rL = rd % L

        base = x_ptr + (rB * C * D + rD) * L + rL
        x_ptrs = base + offs_c[:, None] * L + offs_l[None, :]
        x = tl.load(x_ptrs, mask=load_mask, other=float("-inf"))

        m = tl.max(x, axis=0)  # [BLOCK_L]
        m = tl.maximum(m, 1e-30)
        log2m = tl.math.log2(m)

        out_ptrs = out_ptr + (rB * D + rD) * L + rL + offs_l
        tl.store(out_ptrs, log2m, mask=mask_l)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, D, L = x.shape
        out = torch.empty((B, 1, D, L), device=x.device, dtype=x.dtype)

        R = B * D * L
        BLOCK_C = 128
        BLOCK_L = 32
        # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
        grid = (256,)

        _max_log2_kernel[grid](x, out, B, C, D, L, R,
                               BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L)
        return out
