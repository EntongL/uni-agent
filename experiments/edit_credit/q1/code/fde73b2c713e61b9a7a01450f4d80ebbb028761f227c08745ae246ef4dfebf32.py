import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_mean_var_kernel(
    x_ptr, mean_ptr, var_ptr,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    # Compute per-channel mean and var over N*HW elements (train mode BatchNorm2d)
    c = tl.program_id(0)
    # Sum over all N*HW elements for channel c
    total = N * HW
    _sum = tl.zeros((1,), dtype=tl.float32)
    _sum_sq = tl.zeros((1,), dtype=tl.float32)
    for base in range(0, total, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # x is [N, C, HW], channel c elements are at n*CW + c*HW + h for n in [0,N), h in [0,HW)
        # We need to gather strided elements: for each n, the slice is at n*C*HW + c*HW + [0:HW]
        # This is complex to do in one pass. Instead, iterate over n.
        # Actually let's just do a flat loop over all elements of this channel.
        # Element (n, c, h) is at index n*C*HW + c*HW + h
        # For a given c, elements are at c*HW + n*C*HW for n=0..N-1, h=0..HW-1
        # This is strided. Let's handle it differently.
        pass
    # Simpler approach: one program per channel, loop over all N*HW elements with stride C
    # Element (n, c, h) at flat index: (n * C + c) * HW + h
    # For fixed c: indices are c*HW + h + n*C*HW for n in [0,N), h in [0,HW)
    # We can iterate n and h
    for n in range(0, N):
        base_idx = (n * C + c) * HW
        for h_base in range(0, HW, BLOCK):
            h_offs = h_base + tl.arange(0, BLOCK)
            mask = h_offs < HW
            vals = tl.load(x_ptr + base_idx + h_offs, mask=mask, other=0.0)
            _sum += tl.sum(vals)
            _sum_sq += tl.sum(vals * vals)
    count = tl.cast(N * HW, tl.float32)
    mean = _sum / count
    var = _sum_sq / count - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn2d_train_apply_kernel(
    x_ptr, other_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    # Apply batchnorm (train mode) and xor with other
    pid = tl.program_id(0)
    total = N * C * HW
    num_programs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_programs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # flat index -> channel: c = (offs // HW) % C
        c = (offs // HW) % C
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        m = tl.load(mean_ptr + c, mask=mask, other=0.0)
        v = tl.load(var_ptr + c, mask=mask, other=1.0)
        w = tl.load(weight_ptr + c, mask=mask, other=1.0)
        b = tl.load(bias_ptr + c, mask=mask, other=0.0)
        normed = (x - m) / tl.sqrt(v + eps) * w + b
        other_val = tl.load(other_ptr + offs, mask=mask, other=0)
        result = ((normed.to(tl.int32) ^ other_val.to(tl.int32))).to(tl.float32)
        tl.store(x_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.batch_norm.eps

        # Allocate temp buffers for mean/var
        mean_buf = torch.empty(C, device=x.device, dtype=torch.float32)
        var_buf = torch.empty(C, device=x.device, dtype=torch.float32)

        # Kernel 1: compute per-channel mean and var (train mode)
        _bn2d_train_mean_var_kernel[(C,)](
            x, mean_buf, var_buf,
            N, C, HW,
            BLOCK=1024,
            num_warps=4,
        )

        # Kernel 2: apply batchnorm and xor
        BLOCK = 1024
        grid = (256,)
        _bn2d_train_apply_kernel[grid](
            x, self.other, mean_buf, var_buf,
            self.batch_norm.weight, self.batch_norm.bias,
            N, C, HW, eps,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return x
