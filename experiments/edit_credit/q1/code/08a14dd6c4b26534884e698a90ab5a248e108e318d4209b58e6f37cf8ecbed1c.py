import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool3d_cumprod_kernel(
    x_ptr, out_ptr,
    N, C, D, H, W,
    OD, OH, OW,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Single fused kernel: adaptive avg pool3d + cumprod along dim 0.
    # Grid: (N * C * OD * OH * OW,)
    # Programs with pid < C*OD*OH*OW handle cumprod for their column.
    # All programs first compute their pooled value, then we do cumprod.
    #
    # Strategy: each program computes one pooled output element.
    # Then, for cumprod along N, programs with the same (c, od, oh, ow)
    # but different n need to be sequential. We handle this by having
    # each program compute the pooled value for all n in its column,
    # then do the cumprod.
    #
    # Better strategy: grid = (C * OD * OH * OW,)
    # Each program handles one column (c, od, oh, ow) across all N.
    # It computes pooled values for all n, then does cumprod.

    pid = tl.program_id(0)
    # pid indexes over C * OD * OH * OW
    ow = pid % OW
    oh = (pid // OW) % OH
    od = (pid // (OW * OH)) % OD
    c = (pid // (OW * OH * OD)) % C

    d_start = (od * D) // OD
    d_end = ((od + 1) * D) // OD
    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    count = (d_end - d_start) * (h_end - h_start) * (w_end - w_start)

    # Precompute the 3D block offsets for the pooling window
    d_off = tl.arange(0, BLOCK_D)
    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)

    acc = 1.0
    for n in range(N):
        total = tl.zeros((BLOCK_D, BLOCK_H, BLOCK_W), dtype=tl.float32)
        for d in range(d_start, d_end, BLOCK_D):
            d_mask = (d + d_off) < d_end
            for h in range(h_start, h_end, BLOCK_H):
                h_mask = (h + h_off) < h_end
                for w in range(w_start, w_end, BLOCK_W):
                    w_mask = (w + w_off) < w_end
                    idx = ((n * C + c) * D + (d + d_off)[:, None, None]) * H * W \
                        + (h + h_off)[None, :, None] * W \
                        + (w + w_off)[None, None, :]
                    mask = d_mask[:, None, None] & h_mask[None, :, None] & w_mask[None, None, :]
                    vals = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                    total += vals
        pooled_val = tl.sum(total) / count
        acc = acc * pooled_val
        out_idx = (n * C + c) * (OD * OH * OW) + od * (OH * OW) + oh * OW + ow
        tl.store(out_ptr + out_idx, acc.to(x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        N, C, D, H, W = x.shape
        OD, OH, OW = self.output_size
        device = x.device
        out = torch.empty((N, C, OD, OH, OW), dtype=x.dtype, device=device)

        cols = C * OD * OH * OW
        grid = (cols,)
        _pool3d_cumprod_kernel[grid](
            x, out, N, C, D, H, W, OD, OH, OW,
            BLOCK_D=4, BLOCK_H=4, BLOCK_W=4,
        )

        return out
