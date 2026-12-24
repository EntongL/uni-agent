import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, H, W, oH, oW,
    TOTAL_OUT,
    TILE_N: tl.constexpr,
    MAX_H: tl.constexpr,
    MAX_W: tl.constexpr,
):
    """
    Each program handles TILE_N output elements.
    Computes adaptive avg pool2d + sigmoid.
    Uses 2D masked loads for the pooling region.
    """
    pid = tl.program_id(0)
    offs_tile = tl.arange(0, TILE_N)
    linear_idx = pid * TILE_N + offs_tile

    valid = linear_idx < TOTAL_OUT

    # Decode (n, c, oh, ow) from linear index in output (N, C, oH, oW)
    ow = linear_idx % oW
    tmp = linear_idx // oW
    oh = tmp % oH
    tmp = tmp // oH
    c = tmp % C
    n = tmp // C

    # Adaptive avg pool boundaries (per-element vectors)
    h_start = (oh * H) // oH
    h_end = ((oh + 1) * H + oH - 1) // oH
    w_start = (ow * W) // oW
    w_end = ((ow + 1) * W + oW - 1) // oW

    # Base offset for x[n, c, 0, 0]
    base = (n * C + c) * (H * W)

    # 2D offsets for pooling region
    h_off = tl.arange(0, MAX_H)  # (MAX_H,)
    w_off = tl.arange(0, MAX_W)  # (MAX_W,)

    # Build 3D index: (TILE_N, MAX_H, MAX_W)
    # For element i, row h, col w: valid if h_start[i] <= h_start[i]+h < h_end[i] and w_start[i] <= w_start[i]+w < w_end[i]
    # h_abs[i, hi] = h_start[i] + hi
    # w_abs[i, wi] = w_start[i] + wi

    # Expand for broadcasting: (TILE_N, 1, 1), (1, MAX_H, 1), (1, 1, MAX_W)
    hs = h_start[:, None, None]  # (TILE_N, 1, 1)
    he = h_end[:, None, None]
    ws = w_start[:, None, None]
    we = w_end[:, None, None]
    ho = h_off[None, :, None]    # (1, MAX_H, 1)
    wo = w_off[None, None, :]    # (1, 1, MAX_W)

    h_abs = hs + ho  # (TILE_N, MAX_H, 1)
    w_abs = ws + wo  # (TILE_N, 1, MAX_W)

    h_mask = (h_abs >= hs) & (h_abs < he)  # (TILE_N, MAX_H, 1)
    w_mask = (w_abs >= ws) & (w_abs < we)  # (TILE_N, 1, MAX_W)
    mask3d = h_mask & w_mask  # (TILE_N, MAX_H, MAX_W)

    # Pointer offsets: base[i] + h_abs[i,hi,0] * W + w_abs[i,0,wi]
    # base is (TILE_N,), need to expand to (TILE_N, 1, 1)
    base3 = base[:, None, None]  # (TILE_N, 1, 1)
    h_ptr_off = h_abs * W        # (TILE_N, MAX_H, 1)
    w_ptr_off = w_abs            # (TILE_N, 1, MAX_W)
    ptr_off = base3 + h_ptr_off + w_ptr_off  # (TILE_N, MAX_H, MAX_W)

    # Load and sum
    vals = tl.load(x_ptr + ptr_off, mask=mask3d, other=0.0)  # (TILE_N, MAX_H, MAX_W)
    acc = tl.sum(vals, axis=1)  # (TILE_N, MAX_W) -- sum over h
    acc = tl.sum(acc, axis=1)   # (TILE_N,) -- sum over w

    # Count valid elements per output
    cnt_f = tl.cast(mask3d, x_ptr.dtype.element_ty)
    area = tl.sum(cnt_f, axis=1)  # (TILE_N, MAX_W)
    area = tl.sum(area, axis=1)   # (TILE_N,)

    # Average and sigmoid
    avg = acc / area
    sig = tl.sigmoid(avg)

    # Store
    tl.store(out_ptr + linear_idx, sig, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_features = out_features

    def forward(self, x):
        N, C, H, W = x.shape
        oH = self.out_features
        oW = self.out_features

        out = torch.empty((N, C, oH, oW), device=x.device, dtype=x.dtype)
        TOTAL_OUT = N * C * oH * oW

        # Determine max pooling region size
        # h_region max = ceil(H / oH) potentially, but actually max is when alignment is worst
        # For safety: max_h = (H + oH - 1) // oH + 1, but typically H // oH or H // oH + 1
        # Actually max region height = ceil(H/oH) when H%oH != 0, else H//oH
        # General bound: floor((oh+1)*H/oH) - floor(oh*H/oH) <= ceil(H/oH)
        # ceil(H/oH) = (H + oH - 1) // oH
        max_h_region = (H + oH - 1) // oH
        max_w_region = (W + oW - 1) // oW

        # Round up to power of 2 for tl.arange, minimum 1
        MAX_H = triton.next_power_of_2(max_h_region)
        MAX_W = triton.next_power_of_2(max_w_region)

        TILE_N = 4
        grid = (triton.cdiv(TOTAL_OUT, TILE_N),)

        _adaptive_avgpool2d_sigmoid_kernel[grid](
            x, out,
            N, C, H, W, oH, oW,
            TOTAL_OUT,
            TILE_N=TILE_N,
            MAX_H=MAX_H,
            MAX_W=MAX_W,
        )
        return out
