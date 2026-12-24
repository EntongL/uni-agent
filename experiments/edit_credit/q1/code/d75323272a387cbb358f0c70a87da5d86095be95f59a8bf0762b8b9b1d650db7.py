import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y,
                            B: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                            BLOCK_H: tl.constexpr):
    # x has shape (B, H, W); softmax is over dim=1 (the H axis), then sigmoid.
    # Grid is (B, H, W); program (b, h, w) owns the single element out[b, h, w].
    # It loads the full softmax column x[b, :, w] (contiguous in H, stride 1),
    # reduces it to a scalar, and stores one scalar element at Y[b, h, w].
    # BLOCK_H is the next power of two >= H; offs_h tiles the column exactly
    # (mask is always true). The column is identical for every h in a (b, w)
    # group, so the scalar is the same for all of them -- matching the reference.
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = tl.arange(0, BLOCK_H)

    col = tl.load(X + (pid_b * H + pid_w) * W + offs_h).to(tl.float32)

    m = tl.max(col, axis=0)
    e = tl.exp(col - m)
    s = tl.sum(e, axis=0)
    sm = e / s

    y = tl.sigmoid(sm)

    tl.store(Y + (pid_b * H + pid_h) * W + pid_w, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        BLOCK_H = triton.next_power_of_2(H)
        grid = (B, H, W)
        _softmax_sigmoid_kernel[grid](x, out, B=B, H=H, W=W, BLOCK_H=BLOCK_H)
        return out
