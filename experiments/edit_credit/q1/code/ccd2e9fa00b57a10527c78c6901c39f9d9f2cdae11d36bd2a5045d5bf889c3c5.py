import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
# Nearest-neighbor upsample (integer scale_factor) + elementwise negation,
# matching reference:  x = nn.Upsample(scale_factor, mode="nearest")(x); return -x
#
# Nearest rule (matches torch.nn.Upsample nearest on this backend):
#     src = clamp(floor(dst * S), 0, N-1)
#
# CRITICAL for Triton-on-Ascend: tl.arange(0, BLOCK) yields FLOAT32 here, and
# pointer arithmetic / tensor indexing requires an INTEGER index.  An fp32
# index (e.g. off_h*S + 0.5, or a raw arange) makes the pointer op a compile
# error ("invalid operands of type pointer<fp32> and float32"), which the
# sandbox misreports as RUNTIME_ERROR and which silently mis-maps indices.
# Therefore every index offset is explicitly cast to int32 and all index
# expressions are kept integer-typed.
#
# Layout: X (B,C,H,W) contiguous, Y (B,C,Hs,Ws) contiguous, Hs=H*S, Ws=W*S.
# Grid: (B, C, NH*NW); pid_t loops tiles over the Hs x Ws plane.
# =====================================================================
@triton.jit
def _upsample_neg_nearest_kernel(
    X, Y,
    C, H, W, Hs, Ws, S,
    NH, NW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)

    x_base = X + (pid_b * C + pid_c) * (H * W)
    y_base = Y + pid_b * (C * Hs * Ws) + pid_c * (Hs * Ws)

    for t in tl.range(pid_t, NH * NW, tl.num_programs(2)):
        ph = t // NW
        pw = t % NW

        # Cast offsets to int32 (arange is fp32 on this backend).
        off_h = ph * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int32)
        off_w = pw * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int32)
        mask = (off_h[:, None] < Hs) & (off_w[None, :] < Ws)

        # Integer nearest-exact index: floor(dst * S), clamped to [0, N-1].
        sh = tl.maximum(tl.minimum(off_h * S, H - 1), 0)
        sw = tl.maximum(tl.minimum(off_w * S, W - 1), 0)

        val = tl.load(x_base + sh[:, None] * W + sw[None, :], mask=mask, other=0.0)
        tl.store(y_base + off_h[:, None] * Ws + off_w[None, :], -val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        S = self.scale_factor
        Hs = H * S
        Ws = W * S

        out = torch.empty((B, C, Hs, Ws), device=x.device, dtype=x.dtype)
        x2d = x.contiguous()
        y2d = out.contiguous()

        BLOCK_H = 16
        BLOCK_W = 16
        NH = triton.cdiv(Hs, BLOCK_H)
        NW = triton.cdiv(Ws, BLOCK_W)

        _upsample_neg_nearest_kernel[(B, C, NH * NW)](
            x2d, y2d,
            C, H, W, Hs, Ws, S,
            NH, NW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
