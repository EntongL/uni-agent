import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    x_ptr,          # (B, F, S) contiguous float32
    out_ptr,        # (B, F2 * S) contiguous float32, F2 = F // 2
    B, F, S, F2, FS,   # FS = F*S, F2S = F2*S
    OUT_COLS,       # F2 * S
    BLOCK_S: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_f = tl.program_id(1)

    b = pid_b
    f = pid_f

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S

    # source offset base for x[b, f, :] and x[b, f + F2, :]
    base_b = b * FS
    a_off = base_b + f * S + offs_s
    bb_off = base_b + (f + F2) * S + offs_s

    a = tl.load(x_ptr + a_off, mask=mask_s)
    bb = tl.load(x_ptr + bb_off, mask=mask_s)

    res = a * tl.sigmoid(bb)

    # out[b, f*S + s]
    out_off = b * OUT_COLS + f * S + offs_s
    tl.store(out_ptr + out_off, res, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, F, S = x.shape
        F2 = F // 2
        FS = F * S
        OUT_COLS = F2 * S

        out = torch.empty((B, OUT_COLS), device=x.device, dtype=x.dtype)

        BLOCK_S = max(16, triton.next_power_of_2(S))
        grid = (B, F2)
        _glu_flatten_kernel[grid](
            x, out,
            B, F, S, F2, FS,
            OUT_COLS,
            BLOCK_S=BLOCK_S,
        )
        return out
