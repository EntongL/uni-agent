import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_cat_kernel(
    x1_ptr, x2_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    out1_ptr, out2_ptr,
    C1, C2, HW, N, eps, BLOCK: tl.constexpr,
):
    # Single grid of 256 programs. x1 planes are processed first, then x2
    # planes. Each plane is one (channel, batch) element; per-channel batch
    # statistics are computed in-kernel and the normalized result is written
    # into the matching region of the concatenated output.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    off = tl.arange(0, BLOCK)
    for plane in range(pid, C1 * N, nprog):
        c = plane % C1
        base = x1_ptr + plane * HW
        out_base = out1_ptr + plane * HW
        s = 0.0
        ss = 0.0
        for start in range(0, HW, BLOCK):
            idx = start + off
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(v)
            ss += tl.sum(v * v)
        mean = s / HW
        var = ss / HW - mean * mean
        inv_std = tl.rsqrt(var + eps)
        w = tl.load(w1_ptr + c)
        b = tl.load(b1_ptr + c)
        for start in range(0, HW, BLOCK):
            idx = start + off
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * inv_std * w + b
            tl.store(out_base + idx, y.to(out1_ptr.dtype.element_ty), mask=mask)
    for plane in range(pid, C2 * N, nprog):
        c = plane % C2
        base = x2_ptr + plane * HW
        out_base = out2_ptr + plane * HW
        s = 0.0
        ss = 0.0
        for start in range(0, HW, BLOCK):
            idx = start + off
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(v)
            ss += tl.sum(v * v)
        mean = s / HW
        var = ss / HW - mean * mean
        inv_std = tl.rsqrt(var + eps)
        w = tl.load(w2_ptr + c)
        b = tl.load(b2_ptr + c)
        for start in range(0, HW, BLOCK):
            idx = start + off
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * inv_std * w + b
            tl.store(out_base + idx, y.to(out2_ptr.dtype.element_ty), mask=mask)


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
            out[:, :C1], out[:, C1:],
            C1, C2, HW, N, self.eps,
            BLOCK=1024,
        )
        return out
