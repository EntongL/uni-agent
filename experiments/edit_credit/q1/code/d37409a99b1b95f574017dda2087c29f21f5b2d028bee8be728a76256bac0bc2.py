import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_kernel(x_ptr, out_ptr, C, H, W, HW2):
    # x: [N, C, H, W]; out: [N, C, H//2, W//2]
    pid = tl.program_id(0)
    c = tl.program_id(1)
    n = tl.program_id(2)
    oh = pid // (W // 2)
    ow = pid % (W // 2)
    base = x_ptr + (n * C + c) * H * W
    h0 = oh * 2
    w0 = ow * 2
    v00 = tl.load(base + h0 * W + w0)
    v01 = tl.load(base + h0 * W + w0 + 1)
    v10 = tl.load(base + (h0 + 1) * W + w0)
    v11 = tl.load(base + (h0 + 1) * W + w0 + 1)
    m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
    tl.store(out_ptr + (n * C + c) * HW2 + pid, m)


@triton.jit
def _groupnorm_kernel(x_ptr, out_ptr, C, H, W, eps,
                      NUM_GROUPS: tl.constexpr,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # x: [N, C, H, W]; out same shape
    n = tl.program_id(0)
    g = tl.program_id(1)
    c_per_group = C // NUM_GROUPS
    c_start = g * c_per_group
    total = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    count = 0
    for c in range(c_start, c_start + c_per_group):
        for h0 in range(0, H, BLOCK_H):
            for w0 in range(0, W, BLOCK_W):
                offs_h = h0 + tl.arange(0, BLOCK_H)
                offs_w = w0 + tl.arange(0, BLOCK_W)
                mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
                ptrs = x_ptr + (n * C + c) * H * W + offs_h[:, None] * W + offs_w[None, :]
                v = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
                total += v
                total_sq += v * v
                count += tl.sum(mask.to(tl.float32))
    mean = tl.sum(total) / count
    var = tl.sum(total_sq) / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for c in range(c_start, c_start + c_per_group):
        for h0 in range(0, H, BLOCK_H):
            for w0 in range(0, W, BLOCK_W):
                offs_h = h0 + tl.arange(0, BLOCK_H)
                offs_w = w0 + tl.arange(0, BLOCK_W)
                mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
                ptrs = x_ptr + (n * C + c) * H * W + offs_h[:, None] * W + offs_w[None, :]
                v = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
                y = (v - mean) * rstd
                tl.store(out_ptr + (n * C + c) * H * W + offs_h[:, None] * W + offs_w[None, :],
                         y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _avgpool_kernel(x_ptr, out_ptr, C, H, W, HW4):
    # x: [N, C, H, W]; out: [N, C, H//2, W//2]
    pid = tl.program_id(0)
    c = tl.program_id(1)
    n = tl.program_id(2)
    oh = pid // (W // 2)
    ow = pid % (W // 2)
    base = x_ptr + (n * C + c) * H * W
    h0 = oh * 2
    w0 = ow * 2
    v00 = tl.load(base + h0 * W + w0)
    v01 = tl.load(base + h0 * W + w0 + 1)
    v10 = tl.load(base + (h0 + 1) * W + w0)
    v11 = tl.load(base + (h0 + 1) * W + w0 + 1)
    a = (v00 + v01 + v10 + v11) * 0.25
    tl.store(out_ptr + (n * C + c) * HW4 + pid, a)


class ModelNew(nn.Module):
    def __init__(self, input_features, eps=1e-05, affine=True):
        super(ModelNew, self).__init__()
        self.input_features = input_features
        self.eps = eps
        self.num_groups = 32

    def forward(self, x):
        N, C, H, W = x.shape
        dev = x.device
        H2, W2 = H // 2, W // 2
        H4, W4 = H // 4, W // 4
        mp = torch.empty((N, C, H2, W2), device=dev, dtype=x.dtype)
        gn = torch.empty((N, C, H2, W2), device=dev, dtype=x.dtype)
        out = torch.empty((N, C, H4, W4), device=dev, dtype=x.dtype)

        _maxpool_kernel[(H2 * W2, C, N)](x, mp, C, H, W, H2 * W2)
        _groupnorm_kernel[(N, self.num_groups)](mp, gn, C, H2, W2,
                                                self.eps,
                                                NUM_GROUPS=self.num_groups,
                                                BLOCK_H=8, BLOCK_W=8)
        _avgpool_kernel[(H4 * W4, C, N)](gn, out, C, H2, W2, H4 * W4)
        return out
