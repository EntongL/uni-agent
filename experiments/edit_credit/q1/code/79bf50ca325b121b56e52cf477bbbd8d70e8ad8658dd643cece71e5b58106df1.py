import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_reduce_kernel(
    X, mean_ptr, var_ptr,
    C, H, W,
    BLOCK: tl.constexpr,
):
    # X: [N, C, H, W] contiguous; reduce over N,H,W per channel
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = n * C * H * W + c * H * W
    total = tl.zeros((), dtype=tl.float32)
    sq_total = tl.zeros((), dtype=tl.float32)
    for off in range(0, H * W, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < H * W
        v = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        sq_total += tl.sum(v * v)
    # atomic accumulate into mean/var buffers indexed by channel
    tl.atomic_add(mean_ptr + c, total)
    tl.atomic_add(var_ptr + c, sq_total)


@triton.jit
def _batchnorm_apply_kernel(
    X, Other, Out, mean_ptr, var_ptr, weight, bias,
    C, H, W, eps,
    BLOCK: tl.constexpr,
):
    # elementwise: out = bitwise_xor(int(bn(x)), int(other)).float()
    total_elems = tl.num_programs(0)  # unused placeholder to satisfy loop form
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw = H * W
    # mean/var computed over N for channel c
    n_count = tl.num_programs(0)
    mean_c = tl.load(mean_ptr + c) / n_count
    var_c = tl.load(var_ptr + c) / n_count
    # unbiased variance
    var_u = var_c / (n_count - 1)
    inv_std = 1.0 / tl.sqrt(var_u + eps)
    w = tl.load(weight + c)
    b = tl.load(bias + c)
    base = n * C * hw + c * hw
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        xv = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        yv = (xv - mean_c) * inv_std * w + b
        # bitwise xor of int(y) and int(other)
        yi = yv.to(tl.int32)
        oi = tl.load(Other + base + idx, mask=mask, other=0).to(tl.int32)
        xr = yi ^ oi
        tl.store(Out + base + idx, xr.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self._eps = self.batch_norm.eps

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        weight = self.batch_norm.weight
        bias = self.batch_norm.bias
        other = self.other.contiguous()

        mean_buf = torch.zeros(c, dtype=torch.float32, device=x.device)
        var_buf = torch.zeros(c, dtype=torch.float32, device=x.device)

        BLOCK = 4096
        grid_red = (n, c)
        _batchnorm_reduce_kernel[grid_red](
            x, mean_buf, var_buf, c, h, w, BLOCK=BLOCK,
        )

        # apply: grid over (N, C); each program loops tiles of H*W
        grid_app = (n, c)
        out = torch.empty_like(x)
        _batchnorm_apply_kernel[grid_app](
            x, other, out, mean_buf, var_buf, weight, bias,
            c, h, w, self._eps, BLOCK=BLOCK,
        )
        return out
