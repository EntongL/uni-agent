import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_stats_kernel(X, Mean, InvStd, N, BLOCK: tl.constexpr):
    # X shape: (N, C) flattened, C = num_features
    # compute mean and inv_std per channel
    # Each program handles one channel
    c = tl.program_id(0)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + c * N + offs, mask=mask, other=0.0)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    mean = total / N
    var = total_sq / N - mean * mean
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    tl.store(Mean + c, mean)
    tl.store(InvStd + c, inv_std)


@triton.jit
def _batchnorm_apply_xor_kernel(X, Other, Weight, Bias, Mean, InvStd, Out,
                                N, C, BLOCK: tl.constexpr):
    # X shape: (batch, C, H, W) = (N*C) total elements
    # Each program handles a tile of elements
    pid = tl.program_id(0)
    total_elements = N * C
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < total_elements
    x = tl.load(X + offs, mask=mask, other=0.0)
    # channel index for each element
    c = (offs // N)
    mean = tl.load(Mean + c, mask=mask, other=0.0)
    inv_std = tl.load(InvStd + c, mask=mask, other=0.0)
    w = tl.load(Weight + c, mask=mask, other=1.0)
    b = tl.load(Bias + c, mask=mask, other=0.0)
    # batchnorm
    x_norm = (x - mean) * inv_std * w + b
    # bitwise xor with other
    other = tl.load(Other + offs, mask=mask, other=0)
    result = (x_norm.to(tl.int32) ^ other.to(tl.int32)).to(tl.float32)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        # x shape: (batch, C, H, W)
        batch, C, H, W = x.shape
        N = batch * H * W  # elements per channel
        total_elements = x.numel()

        # Compute batchnorm stats
        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        inv_std = torch.empty(C, device=x.device, dtype=torch.float32)

        _batchnorm_stats_kernel[(C,)](
            x, mean, inv_std, N,
            BLOCK=1024,
        )

        # Apply batchnorm + xor
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(total_elements, BLOCK),)
        _batchnorm_apply_xor_kernel[grid](
            x, self.other, self.batch_norm.weight, self.batch_norm.bias,
            mean, inv_std, out,
            N, C,
            BLOCK=BLOCK,
        )
        return out
