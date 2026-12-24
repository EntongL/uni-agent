import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_kernel(x_ptr, out_ptr, N, C, H, W, eps, BLOCK: tl.constexpr):
    # BatchNorm2d in training mode: normalize over (N, H, W) per channel
    # Each program handles one channel
    c = tl.program_id(0)
    total = N * H * W
    _sum = tl.zeros((), dtype=tl.float32)
    _sq_sum = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # idx is linear over (N, H*W): n = idx // (H*W), hw = idx % (H*W)
        n = idx // (H * W)
        hw = idx % (H * W)
        global_idx = n * C * H * W + c * H * W + hw
        vals = tl.load(x_ptr + global_idx, mask=mask, other=0.0).to(tl.float32)
        _sum += tl.sum(vals)
        _sq_sum += tl.sum(vals * vals)
    mean = _sum / total
    var = _sq_sum / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n = idx // (H * W)
        hw = idx % (H * W)
        global_idx = n * C * H * W + c * H * W + hw
        vals = tl.load(x_ptr + global_idx, mask=mask, other=0.0).to(tl.float32)
        out = (vals - mean) * rstd
        tl.store(out_ptr + global_idx, out.to(x_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _groupnorm_kernel(x_ptr, out_ptr, N, C, H, W, num_groups, eps, BLOCK: tl.constexpr):
    # Each program handles one (n, group) pair
    pid = tl.program_id(0)
    n = pid // num_groups
    g = pid % num_groups
    c_per_group = C // num_groups
    total = c_per_group * H * W
    _sum = tl.zeros((), dtype=tl.float32)
    _sq_sum = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        c_local = idx // (H * W)
        hw = idx % (H * W)
        channel = g * c_per_group + c_local
        global_idx = n * C * H * W + channel * H * W + hw
        vals = tl.load(x_ptr + global_idx, mask=mask, other=0.0).to(tl.float32)
        _sum += tl.sum(vals)
        _sq_sum += tl.sum(vals * vals)
    mean = _sum / total
    var = _sq_sum / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        c_local = idx // (H * W)
        hw = idx % (H * W)
        channel = g * c_per_group + c_local
        global_idx = n * C * H * W + channel * H * W + hw
        vals = tl.load(x_ptr + global_idx, mask=mask, other=0.0).to(tl.float32)
        out = (vals - mean) * rstd
        tl.store(out_ptr + global_idx, out.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        # Step 1: BatchNorm2d (training mode, batch stats, no affine)
        bn_out = torch.empty_like(x)
        _bn2d_train_kernel[(C,)](
            x, bn_out, N, C, H, W, 1e-5, BLOCK=256,
            num_warps=2,
        )
        # Step 2: GroupNorm
        out = torch.empty_like(x)
        grid = (N * self.num_groups,)
        _groupnorm_kernel[grid](
            bn_out, out, N, C, H, W, self.num_groups, 1e-5, BLOCK=256,
            num_warps=2,
        )
        return out
