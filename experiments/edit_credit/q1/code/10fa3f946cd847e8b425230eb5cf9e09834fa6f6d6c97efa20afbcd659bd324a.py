import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cos_kernel(X, Y,
                    M, W,
                    PAD_L, PAD_R, PV,
                    BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_w = tl.program_id(1)
    offs = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    in_left = offs < PAD_L
    src = offs - PAD_L
    in_right = (offs >= (W + PAD_L))
    in_mid = (~in_left) & (~in_right)

    xmask = in_mid & (src < W)
    x = tl.load(X + pid_m * W + src, mask=xmask, other=0.0)

    val = tl.where(in_mid, x, PV)
    val = tl.where(in_left | in_right, PV, val)
    out = tl.cos(val)

    ymask = offs < (W + PAD_L + PAD_R)
    tl.store(Y + pid_m * (W + PAD_L + PAD_R) + offs, out, mask=ymask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_l = int(padding_size[0])
        self.pad_r = int(padding_size[1])
        self.pad_value = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        M, W = x.shape
        W_out = W + self.pad_l + self.pad_r
        y = torch.empty((M, W_out), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        grid = (M, triton.cdiv(W_out, BLOCK_SIZE))
        _pad_cos_kernel[grid](x, y, M, W, self.pad_l, self.pad_r, self.pad_value,
                              BLOCK_SIZE=BLOCK_SIZE)
        return y
