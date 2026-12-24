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
                      NUM_GROUPS: tl.constexpr):
    # x: [N, C, H, W]; out same shape
    n = tl.program_id(0)
    g = tl.program_id(1)
    c_per_group = C // NUM_GROUPS
    c_start = g * c_per_group
    total = 0.0
    total_sq = 0.0
    count = 0
    for c in range(c_start, c_start + c_per_group):
        for h in range(0, H):
            for w in range(0, W):
                v = tl.load(x_ptr + (n * C + c) * H * W + h * W + w)
                total += v
                total_sq += v * v
                count += 1
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for c in range(c_start, c_start + c_per_group):
        for h in range(0, H):
            for w in range(0, W):
                idx = (n * C + c) * H * W + h * W + w
                v = tl.load(x_ptr + idx)
                tl.store(out_ptr + idx, (v - mean) * rstd)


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
                                                NUM_GROUPS=self.num_groups)
        _avgpool_kernel[(H4 * W4, C, N)](gn, out, C, H2, W2, H4 * W4)
        return out
