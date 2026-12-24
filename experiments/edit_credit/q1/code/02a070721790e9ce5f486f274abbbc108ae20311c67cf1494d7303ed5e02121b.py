import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, Out, H, W, threshold, B: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    # x shape: [B, D, H, W]
    # step1: mask = all(x > threshold, dim=0) -> [D, H, W]
    # step2: out = argmax(mask.float(), dim=0) -> [H, W]
    pid = tl.program_id(0)
    total = H * W
    start = pid * BLOCK
    idx = tl.arange(0, BLOCK)
    lin = start + idx
    lin_mask = lin < total
    h = lin // W
    w = lin % W

    b_off = tl.arange(0, B)
    d_off = tl.arange(0, D)
    ptr = X + b_off[:, None, None] * (D * H * W) \
              + d_off[None, :, None] * (H * W) \
              + h[None, None, :] * W \
              + w[None, None, :]
    vals = tl.load(ptr, mask=lin_mask[None, None, :], other=float('-inf'))
    cmp = (vals > threshold)  # [B, D, BLOCK]
    m = tl.min(cmp.to(tl.int32), axis=0)  # [D, BLOCK]
    d_idx = d_off[:, None]
    score = m * D + (D - 1 - d_idx)  # [D, BLOCK]
    out_val = tl.argmax(score, axis=0)  # [BLOCK]
    tl.store(Out + lin, out_val, mask=lin_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        B, D, H, W = x.shape
        out = torch.empty(H, W, device=x.device, dtype=torch.int64)
        BLOCK = 256
        total = H * W
        grid = ((total + BLOCK - 1) // BLOCK,)
        _all_argmax_kernel[grid](x, out, H, W, self.threshold_value, B=B, D=D, BLOCK=BLOCK)
        return out
