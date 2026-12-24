import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    x_ptr,          # (B, F, S) contiguous
    out_ptr,        # (B, F2 * S) contiguous, F2 = F // 2
    F, S, F2, FS,           # FS = F * S
    OUT_COLS,               # F2 * S
    NFB,                    # cdiv(F2, FB)
    FB: tl.constexpr,
    BS: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_fb = tl.program_id(1)

    b = pid_b
    f_start = pid_fb * FB

    offs_f = f_start + tl.arange(0, FB)     # [FB]
    offs_s = tl.arange(0, BS)               # [BS]

    mask_f = offs_f < F2                    # [FB]
    mask_s = offs_s < S                     # [BS]
    mask_2d = mask_f[:, None] & mask_s[None, :]

    base_b = b * FS

    a_off = base_b + (offs_f[:, None]) * S + offs_s[None, :]
    bb_off = base_b + (offs_f[:, None] + F2) * S + offs_s[None, :]

    a = tl.load(x_ptr + a_off, mask=mask_2d, other=0.0)
    bb = tl.load(x_ptr + bb_off, mask=mask_2d, other=0.0)

    res = a * tl.sigmoid(bb)

    out_off = b * OUT_COLS + (offs_f[:, None]) * S + offs_s[None, :]
    tl.store(out_ptr + out_off, res, mask=mask_2d)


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

        FB = 4
        BS = triton.next_power_of_2(S)
        NFB = (F2 + FB - 1) // FB
        grid = (B, NFB)
        _glu_flatten_kernel[grid](
            x, out,
            F, S, F2, FS,
            OUT_COLS,
            NFB,
            FB=FB,
            BS=BS,
        )
        return out
