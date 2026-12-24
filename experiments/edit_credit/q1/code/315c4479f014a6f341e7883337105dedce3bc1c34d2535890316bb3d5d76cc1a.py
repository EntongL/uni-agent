import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, H, W, BLOCK_SIZE: tl.constexpr):
    # Each program handles one (b, w) pair.
    # Softmax is over dim=1 (height). The H slice for fixed (b,w) is a strided
    # vector with stride W, so we iterate over it with scalar (1-element) tiles.
    b = tl.program_id(0)
    w = tl.program_id(1)

    base = b * H * W + w

    # --- first pass: max ---
    h = tl.arange(0, BLOCK_SIZE)
    mask = h < H
    offs = base + h * W
    x = tl.load(X + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)

    # --- second pass: exp sum ---
    expx = tl.exp(x - m)
    expp = tl.where(mask, expx, 0.0)
    l = tl.sum(expp, 0)

    # --- third pass: store sigmoid(softmax) ---
    s = expp / l
    out = 1.0 / (1.0 + tl.exp(-s))
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        B, H, W = shape[0], shape[1], shape[2]
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(H)
        _softmax_sigmoid_kernel[(B, W)](x, y, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return y


if __name__ == "__main__":
    import torch.nn.functional as F

    def ref(x):
        return torch.sigmoid(F.softmax(x, dim=1))

    for B, H, W in [(16, 32, 32), (3, 5, 7), (1, 1, 1), (4, 3, 11)]:
        xt = torch.randn(B, H, W)
        r = ref(xt)
        c = ModelNew()(xt)
        print((B, H, W), float((r - c).abs().max().item()))
