import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    C, HW, N, eps, BLOCK: tl.constexpr,
):
    # grid: (256,). Each program loops over (channel, batch) planes.
    planes = C * N
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for plane in range(pid, planes, nprog):
        c = plane % C
        n = plane // C
        base = x_ptr + plane * HW
        out_base = out_ptr + plane * HW
        off = tl.arange(0, BLOCK)
        total = tl.zeros((BLOCK,), dtype=tl.float32)
        total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, HW, BLOCK):
            idx = start + off
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            total += v
            total_sq += v * v
        mean = tl.sum(total) / HW
        var = tl.sum(total_sq) / HW - mean * mean
        inv_std = tl.rsqrt(var + eps)
        w = tl.load(weight_ptr + c)
        b = tl.load(bias_ptr + c)
        for start in range(0, HW, BLOCK):
            idx = start + off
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
        # x1 result occupies channels [0, C1) of out; x2 occupies [C1, C1+C2).
        out1 = out[:, :C1]
        out2 = out[:, C1:]
        _bn2d_kernel[(256,)](
            x1, self.bn1.weight, self.bn1.bias, out1,
            C1, HW, N, self.eps, BLOCK=1024,
        )
        _bn2d_kernel[(256,)](
            x2, self.bn2.weight, self.bn2.bias, out2,
            C2, HW, N, self.eps, BLOCK=1024,
        )
        return out
