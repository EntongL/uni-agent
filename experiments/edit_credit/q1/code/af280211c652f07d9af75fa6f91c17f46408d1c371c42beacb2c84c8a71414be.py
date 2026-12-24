import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, sum_ptr, sumsq_ptr, batch, spatial,
                     BLOCK_S: tl.constexpr):
    c = tl.program_id(0)
    # Accumulate over every batch element for this channel.
    total = tl.zeros((), dtype=tl.float32)
    totalsq = tl.zeros((), dtype=tl.float32)
    for n in range(0, batch):
        base = x_ptr + (n * tl.num_programs(0) + c) * spatial
        offs = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = offs < spatial
        v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        totalsq += tl.sum(v * v)
    tl.atomic_add(sum_ptr + c, total)
    tl.atomic_add(sumsq_ptr + c, totalsq)


@triton.jit
def _bn_apply_kernel(x_ptr, sum_ptr, sumsq_ptr, weight_ptr, bias_ptr,
                     out_ptr, batch, spatial, eps, out_channel_offset,
                     BLOCK_S: tl.constexpr):
    c = tl.program_id(0)
    s = tl.load(sum_ptr + c).to(tl.float32)
    sq = tl.load(sumsq_ptr + c).to(tl.float32)
    n = batch * spatial
    mean = s / n
    var = sq / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    scale = (w * rstd).to(x_ptr.dtype.element_ty)
    shift = (b - mean * scale).to(x_ptr.dtype.element_ty)
    for nb in range(0, batch):
        offs = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = offs < spatial
        base_in = x_ptr + (nb * tl.num_programs(0) + c) * spatial
        base_out = out_ptr + (nb * (out_channel_offset + tl.num_programs(0))
                              + c) * spatial
        v = tl.load(base_in + offs, mask=mask, other=0.0)
        o = v * scale + shift
        tl.store(base_out + offs, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        # BatchNorm2d default affine parameters
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        batch = x1.shape[0]
        h, w = x1.shape[2], x1.shape[3]
        spatial = h * w
        dev = x1.device
        out = torch.empty((batch, self.num_features1 + self.num_features2, h, w),
                          dtype=x1.dtype, device=dev)
        BLOCK_S = 1024
        nb = triton.cdiv(spatial, BLOCK_S)
        s1 = torch.zeros(self.num_features1, dtype=torch.float32, device=dev)
        sq1 = torch.zeros(self.num_features1, dtype=torch.float32, device=dev)
        s2 = torch.zeros(self.num_features2, dtype=torch.float32, device=dev)
        sq2 = torch.zeros(self.num_features2, dtype=torch.float32, device=dev)
        _bn_stats_kernel[(self.num_features1, nb)](x1, s1, sq1, batch, spatial,
                                                   BLOCK_S=BLOCK_S)
        _bn_stats_kernel[(self.num_features2, nb)](x2, s2, sq2, batch, spatial,
                                                   BLOCK_S=BLOCK_S)
        _bn_apply_kernel[(self.num_features1, nb)](
            x1, s1, sq1, self.w1, self.b1, out, batch, spatial, self.eps, 0,
            BLOCK_S=BLOCK_S)
        _bn_apply_kernel[(self.num_features2, nb)](
            x2, s2, sq2, self.w2, self.b2, out, batch, spatial, self.eps,
            self.num_features1, BLOCK_S=BLOCK_S)
        return out
