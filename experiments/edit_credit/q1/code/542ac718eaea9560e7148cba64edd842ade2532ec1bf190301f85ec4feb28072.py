import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x_ptr, mean_ptr, inv_std_ptr, weight_ptr, bias_ptr, out_ptr,
    C, num_spatial, N,
    BLOCK: tl.constexpr,
):
    # One program per output channel of the concatenated result.
    c = tl.program_id(0)
    mean = tl.load(mean_ptr + c)
    inv_std = tl.load(inv_std_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    for n in range(0, N):
        base = (n * C + c) * num_spatial
        for i in range(0, tl.cdiv(num_spatial, BLOCK)):
            offs = i * BLOCK + tl.arange(0, BLOCK)
            mask = offs < num_spatial
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean) * inv_std * w + b
            tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        N = x1.shape[0]
        H, W = x1.shape[2], x1.shape[3]
        num_spatial = H * W
        C = self.num_features1 + self.num_features2

        # Concatenate inputs and batchnorm parameters along the channel dim.
        x = torch.cat([x1, x2], dim=1).contiguous()
        out = torch.empty_like(x)

        m1, s1 = self._bn_params(self.bn1, x1)
        m2, s2 = self._bn_params(self.bn2, x2)
        mean = torch.cat([m1, m2])
        inv_std = torch.cat([s1, s2])
        weight = torch.cat([self.bn1.weight, self.bn2.weight])
        bias = torch.cat([self.bn1.bias, self.bn2.bias])

        BLOCK = 1024
        _bn_cat_kernel[(C,)](
            x, mean, inv_std, weight, bias, out,
            C, num_spatial, N,
            BLOCK=BLOCK,
        )
        return out

    def _bn_params(self, bn, x):
        if self.training:
            mean = x.detach().mean(dim=(0, 2, 3)).to(torch.float32)
            var = x.detach().var(dim=(0, 2, 3), unbiased=False).to(torch.float32)
            inv_std = 1.0 / torch.sqrt(var + bn.eps)
        else:
            mean = bn.running_mean.to(torch.float32)
            inv_std = 1.0 / torch.sqrt(bn.running_var.to(torch.float32) + bn.eps)
        return mean.contiguous(), inv_std.contiguous()
