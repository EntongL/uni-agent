import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, sum_ptr, sumsq_ptr, N, C, H, W, BLOCK: tl.constexpr):
    # one program per channel
    c = tl.program_id(0)
    base = c * H * W
    total = H * W
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    tl.store(sum_ptr + c, s)
    tl.store(sumsq_ptr + c, sq)


@triton.jit
def _bn_apply_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr, sum_ptr, sumsq_ptr,
                     eps, N, C, H, W, C1, BLOCK: tl.constexpr):
    # normalize a batch of channels and write into output
    c = tl.program_id(0)
    n = tl.program_id(1)
    base = n * C * H * W + c * H * W
    total = H * W
    s = tl.load(sum_ptr + c)
    sq = tl.load(sumsq_ptr + c)
    mean = s / total
    var = sq / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = self.num_features2
        dev = x1.device
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=dev)
        s1 = torch.empty(C1, dtype=torch.float32, device=dev)
        sq1 = torch.empty(C1, dtype=torch.float32, device=dev)
        s2 = torch.empty(C2, dtype=torch.float32, device=dev)
        sq2 = torch.empty(C2, dtype=torch.float32, device=dev)

        BLOCK = 1024
        _bn_stats_kernel[(C1,)](x1, s1, sq1, N, C1, H, W, BLOCK=BLOCK)
        _bn_stats_kernel[(C2,)](x2, s2, sq2, N, C2, H, W, BLOCK=BLOCK)
        _bn_apply_kernel[(C1, N)](x1, out, self.w1, self.b1, s1, sq1,
                                  self.eps, N, C1, H, W, C1, BLOCK=BLOCK)
        out2 = out[:, C1:]
        _bn_apply_kernel[(C2, N)](x2, out2, self.w2, self.b2, s2, sq2,
                                  self.eps, N, C2, H, W, C2, BLOCK=BLOCK)
        return out
