import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_apply_kernel(
    X, Other, Out, mean_ptr, var_ptr, weight, bias,
    C, HW, total_elems, eps,
    BLOCK: tl.constexpr,
):
    # Apply batchnorm (training mode, stats precomputed) + bitwise_xor
    # result = (x - mean) * inv_std * w + b
    # out = (int(result) ^ int(other)).float()
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = total_elems // num_progs
    start = pid * stride
    end = start + stride
    if pid == num_progs - 1:
        end = total_elems
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        xv = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ov = tl.load(Other + idx, mask=mask, other=0.0)
        ch = (idx // HW) % C
        w = tl.load(weight + ch, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias + ch, mask=mask, other=0.0).to(tl.float32)
        mean_c = tl.load(mean_ptr + ch, mask=mask, other=0.0).to(tl.float32)
        var_c = tl.load(var_ptr + ch, mask=mask, other=1.0).to(tl.float32)
        inv_std = 1.0 / tl.sqrt(var_c + eps)
        yv = (xv - mean_c) * inv_std * w + b
        yi = yv.to(tl.int32)
        oi = ov.to(tl.int32)
        xr = yi ^ oi
        tl.store(Out + idx, xr.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        hw = h * w
        total_elems = x.numel()
        other = self.other.contiguous()
        out = torch.empty_like(x)

        # Compute batch statistics in PyTorch to match exactly
        # Training mode: mean and unbiased var over N, H, W for each channel
        mean = x.mean(dim=(0, 2, 3), keepdim=True).squeeze(0).to(torch.float32)
        var = x.var(dim=(0, 2, 3), unbiased=True, keepdim=True).squeeze(0).to(torch.float32)

        eps = self.batch_norm.eps
        BLOCK = 1024
        grid = (256,)
        _bn_xor_apply_kernel[grid](
            x, other, out,
            mean, var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            c, hw, total_elems, eps,
            BLOCK=BLOCK,
        )
        return out
