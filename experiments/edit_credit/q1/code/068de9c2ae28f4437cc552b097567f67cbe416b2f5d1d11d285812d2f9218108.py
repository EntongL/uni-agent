import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(x_ptr, mean_ptr, var_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(pid * BLOCK_SIZE, n, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += v
        acc2 += v * v
    s = tl.sum(acc, axis=0)
    s2 = tl.sum(acc2, axis=0)
    m = s / n
    # unbiased (Bessel) variance, matching nn.BatchNorm2d
    var = (s2 / n - m * m) * (n / (n - 1.0))
    tl.store(mean_ptr, m)
    tl.store(var_ptr, var)


@triton.jit
def _bn_normalize_kernel(x_ptr, mean_ptr, var_ptr, w_ptr, b_ptr, out_ptr,
                         n, hw, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    mean = tl.load(mean_ptr)
    var = tl.load(var_ptr)
    inv_std = 1.0 / tl.sqrt(var + eps)
    for off in range(pid * BLOCK_SIZE, n, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        c = idx // hw
        w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + c, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * inv_std * w + b
        tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        hw = x.shape[2] * x.shape[3]
        dev = x.device
        mean = torch.empty((), device=dev, dtype=torch.float32)
        var = torch.empty((), device=dev, dtype=torch.float32)
        grid = (256,)
        _bn_reduce_kernel[grid](x, mean, var, n, BLOCK_SIZE=4096)
        output = torch.empty_like(x)
        _bn_normalize_kernel[grid](x, mean, var, self.bn.weight, self.bn.bias,
                                   output, n, hw, self.bn.eps, BLOCK_SIZE=4096)
        return output
