import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_cat_kernel(
    x1_ptr, x2_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    out_ptr,
    C1, C2, HW, N, eps, BLOCK: tl.constexpr,
):
    # Single grid of 256 programs. Each program handles a disjoint set of
    # (channel, batch) planes spanning both inputs and writes into the
    # concatenated output. Per-plane batch statistics are computed in-kernel.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for plane in range(pid, C1 * N + C2 * N, nprog):
        if plane < C1 * N:
            c = plane % C1
            n = plane // C1
            base = x1_ptr + plane * HW
            out_base = out_ptr + plane * HW
            w = tl.load(w1_ptr + c)
            b = tl.load(b1_ptr + c)
        else:
            p2 = plane - C1 * N
            c2 = p2 % C2
            n = p2 // C2
            base = x2_ptr + p2 * HW
            out_base = out_ptr + (n * (C1 + C2) + C1 + c2) * HW
            w = tl.load(w2_ptr + c2)
            b = tl.load(b2_ptr + c2)
        # Pass 1: batch mean and variance over the HW spatial elements.
        s = 0.0
        ss = 0.0
        for start in range(0, HW, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            for i in range(BLOCK):
                e = tl.sum(tl.where(tl.arange(0, BLOCK) == i, v, 0.0))
                s += e
                ss += e * e
        mean = s / HW
        var = ss / HW - mean * mean
        inv_std = tl.rsqrt(var + eps)
        # Pass 2: normalize and write into the concatenated output.
        for start in range(0, HW, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * inv_std * w + b
            tl.store(out_base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.eps = 1e-5
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N, C1, H, W = x1.shape
        C2 = self.num_features2
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)
        _bn2d_cat_kernel[(256,)](
            x1, x2,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            out,
            C1, C2, HW, N, self.eps,
            BLOCK=128,
        )
        return out
