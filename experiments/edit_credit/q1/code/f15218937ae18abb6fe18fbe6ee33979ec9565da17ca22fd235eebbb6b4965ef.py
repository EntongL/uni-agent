import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_batchnorm_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    rmean_ptr,
    rvar_ptr,
    N,
    HW,
    eps,
    momentum,
    BLOCK: tl.constexpr,
):
    # one program per channel c; loop over all N*HW samples
    c = tl.program_id(0)
    total = N * HW
    offs = tl.arange(0, BLOCK)
    x_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    x_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, total, BLOCK):
        idx = start + offs
        mask = idx < total
        # element (n, hw) of channel c lives at n * HW + hw ; channel stride is N*HW
        x = tl.load(x_ptr + c * total + idx, mask=mask, other=0.0).to(tl.float32)
        x_sum += x
        x_sq += x * x
    s = tl.sum(x_sum)
    sq = tl.sum(x_sq)
    mean = s / total
    # unbiased variance (matches nn.BatchNorm2d)
    var = (sq - s * s / total) / (total - 1)
    inv_std = tl.rsqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)

    for start in range(0, total, BLOCK):
        idx = start + offs
        mask = idx < total
        x = tl.load(x_ptr + c * total + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * inv_std * w + b
        tl.store(out_ptr + c * total + idx, y, mask=mask)

    # update running stats (train mode, momentum)
    old_mean = tl.load(rmean_ptr + c).to(tl.float32)
    old_var = tl.load(rvar_ptr + c).to(tl.float32)
    new_mean = (1.0 - momentum) * old_mean + momentum * mean
    new_var = (1.0 - momentum) * old_var + momentum * var
    tl.store(rmean_ptr + c, new_mean)
    tl.store(rvar_ptr + c, new_var)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.momentum = 0.1
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('rmean1', torch.zeros(num_features1))
        self.register_buffer('rvar1', torch.ones(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))
        self.register_buffer('rmean2', torch.zeros(num_features2))
        self.register_buffer('rvar2', torch.ones(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)

        BLOCK = 1024
        _bn_batchnorm_kernel[(C1,)](
            x1, out[:, :C1], self.weight1, self.bias1,
            self.rmean1, self.rvar1, N, HW, self.eps, self.momentum,
            BLOCK=BLOCK,
        )
        _bn_batchnorm_kernel[(C2,)](
            x2, out[:, C1:], self.weight2, self.bias2,
            self.rmean2, self.rvar2, N, HW, self.eps, self.momentum,
            BLOCK=BLOCK,
        )
        return out
