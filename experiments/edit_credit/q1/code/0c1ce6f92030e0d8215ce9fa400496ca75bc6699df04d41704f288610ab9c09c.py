import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_sign_kernel(x_ptr, out_ptr,
                     B, C, S,
                     BLOCK_SIZE: tl.constexpr):
    # each program handles one (b, c) row across S
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (b * (2 * C) + 0) * S  # not used directly, offsets computed
    a_base = (b * (2 * C) + c) * S
    bb_base = (b * (2 * C) + (c + C)) * S
    out_base = (b * C + c) * S

    block_start = tl.program_id(2) * BLOCK_SIZE
    offset = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offset < S
    a = tl.load(x_ptr + a_base + offset, mask=mask)
    b_val = tl.load(x_ptr + bb_base + offset, mask=mask)
    y = a * tl.sigmoid(b_val)
    y = tl.sign(y)
    tl.store(out_ptr + out_base + offset, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, IC, S = x.shape
        C = IC // 2
        out = torch.empty((B, C, S), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (B, C, triton.cdiv(S, BLOCK_SIZE))
        _glu_sign_kernel[grid](x, out, B, C, S, BLOCK_SIZE=BLOCK_SIZE)
        return out
