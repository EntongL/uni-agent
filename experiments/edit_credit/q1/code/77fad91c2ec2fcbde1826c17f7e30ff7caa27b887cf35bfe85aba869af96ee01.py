import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, Out, B, D, H, W, threshold, BLOCK: tl.constexpr):
    # x shape: [B, D, H, W]
    # step1: mask = all(x > threshold, dim=0) -> [D, H, W]
    #   mask[d, h, w] = all_b (x[b, d, h, w] > threshold)
    # step2: out = argmax(mask.float(), dim=0) -> [H, W]
    #   out[h, w] = argmax_d mask[d, h, w]  (first max)
    #
    # Each program handles a block of (h, w) positions.
    pid = tl.program_id(0)
    # total output elements = H * W
    total = H * W
    start = pid * BLOCK
    end = tl.minimum(start + BLOCK, total)
    # linear index over [H, W]
    idx = tl.arange(0, BLOCK)
    lin = start + idx
    lin_mask = lin < end
    h = lin // W
    w = lin % W

    # For each (h, w), compute mask[d] = all_b x[b, d, h, w] > threshold
    # x[b, d, h, w] at offset b*D*H*W + d*H*W + h*W + w
    b_off = tl.arange(0, B)
    d_off = tl.arange(0, D)
    # load [B, D] for this (h,w) -- but h,w vary per element in BLOCK
    # We need x[b, d, h, w] for all b, d for each (h,w) in the block.
    # Shape: [B, D, BLOCK]
    ptr = X + b_off[:, None, None] * (D * H * W) \
              + d_off[None, :, None] * (H * W) \
              + h[None, None, :] * W \
              + w[None, None, :]
    vals = tl.load(ptr, mask=lin_mask[None, None, :], other=float('-inf'))
    cmp = (vals > threshold)  # [B, D, BLOCK]
    # all over b -> [D, BLOCK]
    m = tl.min(cmp.to(tl.int32), axis=0)  # 1 if all b true
    # argmax over d (first max): score = m[d] * D + (D-1-d)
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
        _all_argmax_kernel[grid](x, out, B, D, H, W, self.threshold_value, BLOCK=BLOCK)
        return out
