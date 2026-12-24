import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(X, Out, N, S, H, pad_left, pad_right,
                       BLOCK_S: tl.constexpr, BLOCK_H: tl.constexpr):
    n = tl.program_id(0)
    s0 = tl.program_id(1)
    h0 = tl.program_id(2)
    # padded length
    Ps = S + pad_left + pad_right
    out_cols = Ps * 2  # stack along new dim -> [N, Ps, H, 2]? No: stack [x,x] -> [2, N, Ps, H]
    # Actually torch.stack([x, x]) where x is [N, Ps, H] gives [2, N, Ps, H]
    # Out shape: [2, N, Ps, H]
    # out index: [k, n, ps, h] -> k * N * Ps * H + n * Ps * H + ps * H + h
    # We compute for k=0 and k=1 (same values)
    s_off = s0 * BLOCK_S + tl.arange(0, BLOCK_S)
    h_off = h0 * BLOCK_H + tl.arange(0, BLOCK_H)
    s_mask = s_off < Ps
    h_mask = h_off < H
    mask = s_mask[:, None] & h_mask[None, :]
    # source column in x: ps - pad_left, valid when in [0, S)
    src_col = (s_off - pad_left)
    src_mask = (src_col >= 0) & (src_col < S)
    full_mask = mask & src_mask[:, None]
    vals = tl.load(X + n * S * H + src_col[:, None] * H + h_off[None, :],
                   mask=full_mask, other=0.0)
    base = n * Ps * H
    # k=0
    tl.store(Out + 0 * N * Ps * H + base + s_off[:, None] * H + h_off[None, :],
             vals, mask=mask)
    # k=1
    tl.store(Out + 1 * N * Ps * H + base + s_off[:, None] * H + h_off[None, :],
             vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        N, S, H = x.shape
        Ps = S + self.pad_left + self.pad_right
        out = torch.empty((2, N, Ps, H), device=x.device, dtype=x.dtype)
        BLOCK_S = 64
        BLOCK_H = 64
        grid = (N, tl.cdiv(Ps, BLOCK_S), tl.cdiv(H, BLOCK_H))
        _pad_stack_kernel[grid](
            x, out, N, S, H, self.pad_left, self.pad_right,
            BLOCK_S=BLOCK_S, BLOCK_H=BLOCK_H,
        )
        return out
