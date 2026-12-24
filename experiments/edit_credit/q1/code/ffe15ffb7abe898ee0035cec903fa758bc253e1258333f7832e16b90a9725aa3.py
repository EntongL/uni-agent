import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_gt_kernel(
    Xp, Op,
    B, C, H, W,
    Ho, Wo,
    TOP, LEFT,
    threshold,
    TOTAL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL

    # decompose flat output index (over B,C,Ho,Wo)
    w_o = offs % Wo
    t1 = offs // Wo
    h_o = t1 % Ho
    t2 = t1 // Ho
    c = t2 % C
    b = t2 // C

    h_i = h_o - TOP
    w_i = w_o - LEFT

    vin = (h_i >= 0) & (h_i < H) & (w_i >= 0) & (w_i < W)
    mask2 = mask & vin

    # input flat index ((b*C + c)*H + h_i)*W + w_i
    in_idx = ((b * C + c) * H + h_i) * W + w_i

    val = tl.load(Xp + in_idx, mask=mask2, other=0.0)
    res = val > threshold

    tl.store(Op + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # padding_size order for ZeroPad2d: (left, right, top, bottom)
        left, right, top, bottom = padding_size
        self.left = int(left)
        self.right = int(right)
        self.top = int(top)
        self.bottom = int(bottom)
        self.threshold = threshold

    def forward(self, x):
        B, C, H, W = x.shape
        Ho = H + self.top + self.bottom
        Wo = W + self.left + self.right
        x = x.contiguous()
        total = B * C * Ho * Wo
        out = torch.empty((B, C, Ho, Wo), dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _zeropad_gt_kernel[grid](
            x, out,
            B, C, H, W,
            Ho, Wo,
            self.top, self.left,
            self.threshold,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
