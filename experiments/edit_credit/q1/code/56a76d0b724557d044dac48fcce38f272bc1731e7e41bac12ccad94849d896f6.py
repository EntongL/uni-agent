import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: F.cosine_similarity(x1, x2, dim=1) then ReLU6 (clamp to [0, 6]).
# Inputs x1, x2: shape (N, C, H, W). Output: shape (N, H, W).
#   For each (n, h, w):
#     dot  = sum_c x1[n,c,h,w] * x2[n,c,h,w]
#     nrm1 = sqrt(sum_c x1[n,c,h,w]**2)
#     nrm2 = sqrt(sum_c x2[n,c,h,w]**2)
#     sim  = dot / (nrm1 * nrm2)
#     out  = clamp(sim, 0, 6)
#
# The reduction dim C is small (e.g. 3). We tile over the flattened (H*W) spatial
# positions for a fixed n and reduce over C. x layout is contiguous (N, C, H, W),
# so element [n, c, hw] is at flat offset n*(C*HW) + c*HW + hw. For a tile of
# consecutive hw positions at channel c the load is a contiguous run along hw, so
# a (C, BLOCK_HW) 2D load is coalesced on the hw axis. Grid is 1D over N*HW_TILES.


@triton.jit
def _cosine_relu6_kernel(
    X1, X2, OUT,
    HW,                       # spatial size per channel = H*W
    CHW,                      # C*HW, the per-n stride
    HW_TILES,                 # number of hw tiles per n (runtime)
    BLOCK_C: tl.constexpr,    # padded C block (power of 2, >= C)
    C_R: tl.constexpr,        # actual C (for masking)
    BLOCK_HW: tl.constexpr,   # spatial tile per program
):
    pid = tl.program_id(0)    # flat over (n, hw-tile)
    n_idx = pid // HW_TILES
    hw_tile = (pid % HW_TILES) * BLOCK_HW

    hw = hw_tile + tl.arange(0, BLOCK_HW)
    c = tl.arange(0, BLOCK_C)

    hw_mask = hw < HW
    c_mask = c < C_R
    mask2d = c_mask[:, None] & hw_mask[None, :]

    base_n = n_idx * CHW
    off = base_n + c[:, None] * HW + hw[None, :]
    x1 = tl.load(X1 + off, mask=mask2d, other=0.0)
    x2 = tl.load(X2 + off, mask=mask2d, other=0.0)

    dot = tl.sum(x1 * x2, axis=0)                 # (BLOCK_HW,)
    nrm1 = tl.sqrt(tl.sum(x1 * x1, axis=0))
    nrm2 = tl.sqrt(tl.sum(x2 * x2, axis=0))

    sim = dot / (nrm1 * nrm2)
    out = tl.minimum(tl.maximum(sim, 0.0), 6.0)   # ReLU6

    tl.store(OUT + n_idx * HW + hw, out, mask=hw_mask)


class ModelNew(nn.Module):
    def forward(self, x1, x2):
        N, C, H, W = x1.shape
        HW = H * W
        CHW = C * HW

        dev = x1.device
        out = torch.empty((N, H, W), device=dev, dtype=x1.dtype)

        x1c = x1.contiguous()
        x2c = x2.contiguous()
        out_flat = out.view(N, HW)  # contiguous (N, HW) view of the (N,H,W) buffer

        BLOCK_HW = 256
        BLOCK_C = int(triton.next_power_of_2(int(C)))  # C >= 1, power-of-2 pad
        HW_TILES = triton.cdiv(HW, BLOCK_HW)
        grid = (N * HW_TILES,)

        _cosine_relu6_kernel[grid](
            x1c, x2c, out_flat,
            HW, CHW, HW_TILES,
            BLOCK_C=BLOCK_C,
            C_R=C,
            BLOCK_HW=BLOCK_HW,
        )
        return out


def get_inputs():
    return [torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)]


def get_init_inputs():
    return []
