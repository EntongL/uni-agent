import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y,
                            B: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                            BLOCK_H: tl.constexpr):
    # x has shape (B, H, W); softmax is over dim=1 (the H axis), then sigmoid.
    # One program per (b, w). Each program owns a full column of H elements
    # (contiguous in H, stride 1). It computes the softmax over the whole
    # column and writes back exactly the H outputs for that column.
    # The H axis is a power of two, so offs_h tiles it exactly and mask is
    # always true; the axis-0 reductions produce scalars that broadcast to
    # the (BLOCK_H,) vector, and the store is a vector store of BLOCK_H.
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_H)

    base = X + (pid_b * H + pid_w) * W
    col = tl.load(base + offs_h).to(tl.float32)

    m = tl.max(col, axis=0)
    e = tl.exp(col - m)
    s = tl.sum(e, axis=0)
    sm = e / s

    y = tl.sigmoid(sm)

    tl.store(Y + (pid_b * H + pid_w) * W + offs_h, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        BLOCK_H = triton.next_power_of_2(H)
        grid = (B, W)
        _softmax_sigmoid_kernel[grid](x, out, B=B, H=H, W=W, BLOCK_H=BLOCK_H)
        return out
