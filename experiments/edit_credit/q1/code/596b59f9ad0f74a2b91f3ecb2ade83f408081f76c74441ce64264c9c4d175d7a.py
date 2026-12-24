import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr, B, C, HW, eps,
               HAS_AFFINE: tl.constexpr, B_PER_PROG, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    b_start = tl.program_id(1) * B_PER_PROG
    b_end = tl.minimum(b_start + B_PER_PROG, B)
    offs = tl.arange(0, BLOCK_SIZE)
    for b in tl.range(b_start, b_end):
        base = (b * C + c) * HW
        s1 = tl.zeros((), dtype=tl.float32)
        s2 = tl.zeros((), dtype=tl.float32)
        for start in tl.range(0, HW, BLOCK_SIZE):
            idx = start + offs
            mask = idx < HW
            x = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            s1 += tl.sum(x, 0)
            s2 += tl.sum(x * x, 0)
        mean = s1 / HW
        var = s2 / HW - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        if HAS_AFFINE:
            w = tl.load(w_ptr + c)
            bias = tl.load(b_ptr + c)
        else:
            w = 1.0
            bias = 0.0
        for start in tl.range(0, HW, BLOCK_SIZE):
            idx = start + offs
            mask = idx < HW
            x = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean) * rstd * w + bias
            tl.store(out_ptr + base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x.new_zeros(1)
            b = x.new_zeros(1)
        # keep total programs (C * num_b_progs) <= 65535
        max_b_progs = 65535 // max(C, 1)
        if max_b_progs < 1:
            max_b_progs = 1
        b_per_prog = triton.cdiv(B, max_b_progs)
        num_b_progs = triton.cdiv(B, b_per_prog)
        _gn_kernel[(C, num_b_progs)](x, w, b, out, B, C, HW, self.eps,
                                     HAS_AFFINE=self.affine,
                                     B_PER_PROG=b_per_prog, BLOCK_SIZE=1024)
        return out
