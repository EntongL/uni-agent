import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(
    x_ptr,
    running_mean_ptr,
    running_var_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    N,
    C,
    HW,
    eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    # index into [N, C, HW] flattened as n * (C * HW) + c * HW + hw
    base = n * (C * HW) + c * HW
    hw = tl.arange(0, BLOCK)
    mask = hw < HW
    x = tl.load(x_ptr + base + hw, mask=mask, other=0.0)

    mean = tl.load(running_mean_ptr + c)
    var = tl.load(running_var_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    inv_std = tl.rsqrt(var + eps)
    y = (x - mean) * inv_std * w + b
    tl.store(out_ptr + base + hw, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        # running stats: default mean=0, var=1 (registered so .npu() moves them)
        self.register_buffer('rmean1', torch.zeros(num_features1))
        self.register_buffer('rvar1', torch.ones(num_features1))
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('rmean2', torch.zeros(num_features2))
        self.register_buffer('rvar2', torch.ones(num_features2))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)

        BLOCK = 128
        grid1 = (N * C1,)
        _bn_normalize_kernel[grid1](
            x1, self.rmean1, self.rvar1, out[:, :C1],
            self.weight1, self.bias1, N, C1, HW, self.eps,
            BLOCK=BLOCK,
        )
        grid2 = (N * C2,)
        _bn_normalize_kernel[grid2](
            x2, self.rmean2, self.rvar2, out[:, C1:],
            self.weight2, self.bias2, N, C2, HW, self.eps,
            BLOCK=BLOCK,
        )
        return out
