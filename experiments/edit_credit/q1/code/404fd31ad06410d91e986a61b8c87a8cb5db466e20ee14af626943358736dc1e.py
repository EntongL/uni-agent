import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(
    X,  # pointer to (B, C, H, W)
    OUT,  # pointer to (B, C, H, W) one-hot indicator
    N,  # total elements = B * C * H * W
    C,  # num classes (int)
    HW,  # H * W (int)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    # n = b*C*HW + c*HW + hw  ->  c = (n // HW) % C,  hw = n % HW
    c = (offs // HW) % C
    hw = offs % HW

    vals = tl.load(X + offs, mask=mask, other=float("-inf"))
    vals = tl.math.tanh(vals)

    onehot = (vals[:, None] == vals[None, :]) & (hw[:, None] == hw[None, :])
    out = tl.max(onehot.to(tl.int32), 1).to(tl.float32)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        N = B * C * H * W
        HW = H * W
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _tanh_one_hot_kernel[grid](x, out, N, C, HW, BLOCK=BLOCK)
        return out.float()
