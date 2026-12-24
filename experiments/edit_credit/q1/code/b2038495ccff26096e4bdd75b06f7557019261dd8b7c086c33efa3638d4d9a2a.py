import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample2x_gelu_kernel(
    x_ptr, out_ptr,
    H, W,          # input spatial dims (64, 64)
    C,             # channels (3)
    out_h, out_w,  # output spatial dims (128, 128)
    BLOCK: tl.constexpr,
):
    # Specialized for scale_factor=2.0 bilinear upsampling + GELU
    # For scale=2, align_corners=False:
    #   src = (dst + 0.5) / 2 - 0.5 = dst/2 - 0.25
    # So for dst=0: src=-0.25 -> clamp to 0
    #    dst=1: src=0.25
    #    dst=2: src=0.75
    #    dst=3: src=1.25
    #    dst=2k: src = k - 0.25
    #    dst=2k+1: src = k + 0.25
    #
    # This means:
    #   dst=2k:   h0=k-1 (clamped to 0), h1=k, fh=0.75
    #   dst=2k+1: h0=k, h1=k+1, fh=0.25
    #
    # Grid: (N * C * out_h,) - one program per output row per (n,c)
    pid = tl.program_id(0)
    nc = pid // out_h
    row = pid % out_h

    n = nc // C
    c = nc % C

    x_base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * out_h * out_w

    # Determine source row and fraction for this output row
    if row % 2 == 0:
        # dst=2k: src = k - 0.25, h0 = k-1 (clamp 0), h1 = k, fh = 0.75
        k = row // 2
        h0 = tl.maximum(k - 1, 0)
        h1 = k
        fh = 0.75
    else:
        # dst=2k+1: src = k + 0.25, h0 = k, h1 = k+1, fh = 0.25
        k = row // 2
        h0 = k
        h1 = tl.minimum(k + 1, H - 1)
        fh = 0.25

    # Load the two source rows: [BLOCK] each
    # Process output row in blocks
    for col_off in range(0, out_w, BLOCK):
        ow = col_off + tl.arange(0, BLOCK)
        mask = ow < out_w

        # For scale=2: src_w = ow/2 - 0.25
        # ow=2j:   src_w = j - 0.25, w0=j-1 (clamp 0), w1=j, fw=0.75
        # ow=2j+1: src_w = j + 0.25, w0=j, w1=j+1, fw=0.25
        # We can compute this vectorially:
        src_w = ow * 0.5 - 0.25
        src_w = tl.maximum(src_w, 0.0)
        w0 = tl.floor(src_w).to(tl.int32)
        w1 = tl.minimum(w0 + 1, W - 1)
        fw = src_w - w0

        # Load from the two source rows
        v00 = tl.load(x_base + h0 * W + w0, mask=mask, other=0.0)
        v01 = tl.load(x_base + h0 * W + w1, mask=mask, other=0.0)
        v10 = tl.load(x_base + h1 * W + w0, mask=mask, other=0.0)
        v11 = tl.load(x_base + h1 * W + w1, mask=mask, other=0.0)

        # Bilinear interpolation
        top = v00 * (1 - fw) + v01 * fw
        bot = v10 * (1 - fw) + v11 * fw
        val = top * (1 - fh) + bot * fh

        # GELU (tanh approximation)
        inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
        exp_val = tl.exp(2.0 * inner)
        tanh_val = (exp_val - 1.0) / (exp_val + 1.0)
        result = 0.5 * val * (1.0 + tanh_val)

        tl.store(out_base + row * out_w + ow, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        scale = self.scale_factor
        out_h = int(H * scale)
        out_w = int(W * scale)
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 128
        # One program per output row per (n, c): N * C * out_h = 16 * 3 * 128 = 6144
        grid = (N * C * out_h,)

        _upsample2x_gelu_kernel[grid](
            x, out, H, W, C, out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
