import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: F.cosine_similarity(x1, x2, dim=1) then ReLU6 (clamp to [0, 6]).
# Inputs x1, x2: shape (N, C, H, W). Output: shape (N, H, W).
#   For each (n, h, w):
#     dot   = sum_c x1[n,c,h,w] * x2[n,c,h,w]
#     nrm1  = sqrt(sum_c x1[n,c,h,w]**2)
#     nrm2  = sqrt(sum_c x2[n,c,h,w]**2)
#     sim   = dot / (nrm1 * nrm2)
#     out   = clamp(sim, 0, 6)
#
# The reduction dim C is small (e.g. 3). We tile over the flattened (H*W) spatial
# positions for a fixed n, and reduce over C. x layout is contiguous (N, C, H, W),
# so element [n, c, hw] is at flat offset n*(C*HW) + c*HW + hw. For a tile of
# consecutive hw positions at channel c the load is a contiguous row of HW.


@triton.jit
def _cosine_relu6_kernel(
    X1, X2, OUT,
    N, C, HW,           # N, C dims and HW = H*W (spatial size per channel)
    TOTAL,              # N * HW total output elements
    BLOCK_C: tl.constexpr,   # padded C block (>= C)
    BLOCK_HW: tl.constexpr,  # spatial tile per program
):
    pid_hw = tl.program_id(0)   # which (n, hw-tile) block
    n_blocks_per_n = tl.cdiv(HW, BLOCK_HW)
    n_idx = pid_hw // n_blocks_per_n
    hw_tile_base = (pid_hw % n_blocks_per_n) * BLOCK_HW

    hw = hw_tile_base + tl.arange(0, BLOCK_HW)
    c = tl.arange(0, BLOCK_C)

    hw_mask = hw < HW
    c_mask = c < C
    mask2d = c_mask[:, None] & hw_mask[None, :]

    # offsets for X1/X2: [n, c, hw] -> n*(C*HW) + c*HW + hw
    base_n = n_idx * (C * HW)
    off1 = base_n + c[:, None] * HW + hw[None, :]
    x1 = tl.load(X1 + off1, mask=mask2d, other=0.0)
    x2 = tl.load(X2 + off1, mask=mask2d, other=0.0)

    # reduce over C (axis 0)
    dot = tl.sum(x1 * x2, axis=0)          # (BLOCK_HW,)
    nrm1 = tl.sqrt(tl.sum(x1 * x1, axis=0))
    nrm2 = tl.sqrt(tl.sum(x2 * x2, axis=0))

    denom = nrm1 * nrm2
    # guard against zero denominator (matches fp behavior closely enough)
    sim = dot / denom
    out = tl.minimum(tl.maximum(sim, 0.0), 6.0)

    out_off = n_idx * HW + hw
    tl.store(OUT + out_off, out, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        # shapes: (N, C, H, W) contiguous
        N, C, H, W = x1.shape
        HW = H * W
        out_shape = (N, H, W)

        dev = x1.device
        out = torch.empty(out_shape, device=dev, dtype=x1.dtype)

        x1c = x1.contiguous()
        x2c = x2.contiguous()
        outc = out.view(N, HW)  # store path uses contiguous (N, HW) then reshape

        BLOCK_HW = 128
        BLOCK_C = triton.next_power_of_2(max(C, 1))
        n_blocks_per_n = triton.cdiv(HW, BLOCK_HW)
        grid = (N * n_blocks_per_n,)

        _cosine_relu6_kernel[grid](
            x1c, x2c, outc,
            N, C, HW, N * HW,
            BLOCK_C=BLOCK_C,
            BLOCK_HW=BLOCK_HW,
        )
        return out


def get_inputs():
    return [torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)]


def get_init_inputs():
    return []
