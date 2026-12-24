import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(X, Out,
                                  B, C, OH, OW, W,
                                  KH, KW,
                                  T: tl.constexpr):
    # 4-D grid (b, c, oh, w_tile). Program owns a contiguous slice of one
    # output row (b, c, oh): T columns. All pointer offsets are built from
    # constexpr arange (the loop var i is a constexpr int), so the BiSheng HIR
    # pass accepts them and there is no runtime non-constexpr pointer offset.
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    pid_w = tl.program_id(3)

    w0 = pid_w * T
    w = w0 + tl.arange(0, T)             # T-lane row slice (OW == T here)
    w_mask = w < OW
    ih = oh * KH + tl.arange(0, KH)      # full input rows for this output row
    iw = w0 + tl.arange(0, KW)           # full input cols for this output col

    base = (b * C + c) * W * (OH * KH) + (oh * KH) * W
    acc = tl.full((T,), float("-inf"), dtype=X.dtype.element_ty)
    for i in range(KH):                  # KH constexpr -> i is a constexpr int
        ihv = base + (ih[i] * W).to(tl.int64) + iw
        v = tl.load(X + ihv, mask=w_mask, other=float("-inf"))
        acc = tl.maximum(acc, v)

    lr = tl.where(acc > 0.0, acc, acc * 0.01)        # LeakyReLU(0.01)
    elu = tl.where(lr > 0.0, lr, 1.0 - tl.exp(-lr))  # ELU(1.0)
    tl.store(Out + (b * C + c) * OH * OW + oh * OW + w, elu, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.in_channels = in_channels

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        KH, KW = self.kh, self.kw
        OH = (H - KH) // KH + 1
        OW = (W - KW) // KW + 1
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        T = 128 if OW >= 128 else triton.next_power_of_2(OW)
        grid = (B, C, OH, triton.cdiv(OW, T))
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, OH, OW, W, KH, KW, T=T,
        )
        return out
