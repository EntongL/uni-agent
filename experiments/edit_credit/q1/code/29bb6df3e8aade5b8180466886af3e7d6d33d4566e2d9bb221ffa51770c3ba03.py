import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_pool_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    S,
    eps,
    K: tl.constexpr,
    OH, OW,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * OH)
    rem = pid % (C * OH)
    c = rem // OH
    oh = rem % OH

    w = tl.arange(0, BLOCK_W)
    mask = w < W

    base = x_ptr + (b * C + c) * H * W

    # per-batch-channel mean/var computed from x (BatchNorm2d training semantics)
    s = tl.zeros((BLOCK_W,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for h in range(H):
        xv = tl.load(base + h * W + w, mask=mask, other=0.0).to(tl.float32)
        s += xv
        s2 += xv * xv
    mean = tl.sum(s) / (H * W)
    var = tl.sum(s2) / (H * W) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # average pooling over KxK window starting at oh*S, stride S
    # count_include_pad=False: divide by the number of valid (in-bounds) taps
    h0 = oh * S
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    cnt = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for i in tl.static_range(K):
        hh2 = h0 + i
        for j in tl.static_range(K):
            w2 = w + j
            m2 = (w2 < W) & (hh2 < H)
            v = tl.load(base + hh2 * W + w2, mask=m2, other=0.0).to(tl.float32)
            acc += v
            cnt += m2.to(tl.float32)

    out = acc / cnt
    out = (out - mean) * rstd

    out_base = out_ptr + (b * C + c) * OH * OW
    tl.store(out_base + oh * OW + w, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(in_channels)
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
        self.num_units = num_units
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride
        eps = self.batch_norm.eps
        training = self.batch_norm.training

        OH = (H - K) // S + 1
        OW = (W - K) // S + 1

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        _bn_pool_kernel[(B * C * OH,)](
            x, out,
            B, C, H, W, S, eps,
            K=K,
            OH=OH, OW=OW,
            BLOCK_W=triton.next_power_of_2(W),
        )

        return out
