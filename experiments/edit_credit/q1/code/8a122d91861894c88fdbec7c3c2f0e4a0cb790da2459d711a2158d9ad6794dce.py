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
    # ConstantPad1d pads the LAST dim (H). Padded length Ph = H + pad_left + pad_right
    Ph = H + pad_left + pad_right
    # out shape: [2, N, S, Ph]  (torch.stack([x, x]) prepends dim 0)
    # out index: [k, n, s, ph] -> k * N * S * Ph + n * S * Ph + s * Ph + ph
    s_off = s0 * BLOCK_S + tl.arange(0, BLOCK_S)
    h_off = h0 * BLOCK_H + tl.arange(0, BLOCK_H)
    s_mask = s_off < S
    h_mask = h_off < Ph
    mask = s_mask[:, None] & h_mask[None, :]
    # source column in x (last dim): ph - pad_left, valid when in [0, H)
    src_col = (h_off - pad_left)
    src_mask = (src_col >= 0) & (src_col < H)
    full_mask = mask & src_mask[None, :]
    vals = tl.load(X + (n * S + s_off[:, None]) * H + src_col[None, :],
                   mask=full_mask, other=0.0)
    base = n * S * Ph + s_off[:, None] * Ph
    # k=0
    tl.store(Out + 0 * N * S * Ph + base + h_off[None, :],
             vals, mask=mask)
    # k=1
    tl.store(Out + 1 * N * S * Ph + base + h_off[None, :],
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
        Ph = H + self.pad_left + self.pad_right
        out = torch.empty((2, N, S, Ph), device=x.device, dtype=x.dtype)
        BLOCK_S = 32
        BLOCK_H = 64
        grid = (N, (S + BLOCK_S - 1) // BLOCK_S, (Ph + BLOCK_H - 1) // BLOCK_H)
        _pad_stack_kernel[grid](
            x, out, N, S, H, self.pad_left, self.pad_right,
            BLOCK_S=BLOCK_S, BLOCK_H=BLOCK_H,
        )
        return out
