import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_train_kernel(
    x_ptr, weight_ptr, bias_ptr,
    out_ptr,
    height, width,
    eps,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    HW = height * width
    x_base = x_ptr + n * HW
    w = tl.load(weight_ptr + n)
    b = tl.load(bias_ptr + n)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, HW, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < HW
        x = tl.load(x_base + offs, mask=mask, other=0.0)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    mean = total / HW
    var = total_sq / HW - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)
    scale = w * inv_std
    shift = b - mean * scale
    for start in range(0, HW, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < HW
        x = tl.load(x_base + offs, mask=mask, other=0.0)
        y = x * scale + shift
        tl.store(out_ptr + n * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.weight1 = nn.Parameter(torch.ones(num_features1))
        self.bias1 = nn.Parameter(torch.zeros(num_features1))
        self.weight2 = nn.Parameter(torch.ones(num_features2))
        self.bias2 = nn.Parameter(torch.zeros(num_features2))

    def forward(self, x1, x2):
        B = x1.shape[0]
        H, W = x1.shape[2], x1.shape[3]
        n1 = self.num_features1
        n2 = self.num_features2
        out = torch.empty((B, n1 + n2, H, W), dtype=x1.dtype, device=x1.device)
        eps = 1e-5
        BLOCK = 1024
        out1 = out[:, :n1, :, :]
        out2 = out[:, n1:, :, :]
        _batchnorm_train_kernel[(n1,)](
            x1, self.weight1, self.bias1,
            out1, H, W, eps, BLOCK=BLOCK,
        )
        _batchnorm_train_kernel[(n2,)](
            x2, self.weight2, self.bias2,
            out2, H, W, eps, BLOCK=BLOCK,
        )
        return out
