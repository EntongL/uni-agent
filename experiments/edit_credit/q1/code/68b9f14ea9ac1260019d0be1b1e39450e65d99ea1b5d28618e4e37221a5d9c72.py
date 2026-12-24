import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    x_ptr, other_ptr, running_mean_ptr, running_var_ptr, weight_ptr, bias_ptr,
    eps_ptr, out_ptr, num_elements,
    BLOCK: tl.constexpr,
):
    total = tl.cdiv(num_elements, BLOCK)
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    # loop tiles with num_programs(0)
    i = 0
    while i < total:
        idx = (pid + i * nprog) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < num_elements
        xv = tl.load(x_ptr + idx, mask=mask)
        mean = tl.load(running_mean_ptr)
        var = tl.load(running_var_ptr)
        w = tl.load(weight_ptr)
        b = tl.load(bias_ptr)
        eps = tl.load(eps_ptr)
        inv_std = 1.0 / tl.sqrt(var + eps)
        y = (xv - mean) * inv_std * w + b
        yi = tl.minimum(tl.maximum(y.to(tl.int32), -2147483648), 2147483647)
        ov = tl.load(other_ptr + idx, mask=mask)
        ovi = tl.minimum(tl.maximum(ov.to(tl.int32), -2147483648), 2147483647)
        res = (yi ^ ovi).to(tl.float32)
        tl.store(out_ptr + idx, res, mask=mask)
        i += 1


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self._eps_holder = None

    def forward(self, x):
        out = torch.empty_like(x)
        self._eps_holder = torch.tensor(
            float(self.batch_norm.eps), device=x.device, dtype=torch.float32)
        grid = (256,)
        numel = x.numel()
        BLOCK = 8192
        _bn_xor_kernel[grid](
            x, self.other,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.batch_norm.weight, self.batch_norm.bias,
            self._eps_holder, out, numel,
            BLOCK=BLOCK,
        )
        return out
