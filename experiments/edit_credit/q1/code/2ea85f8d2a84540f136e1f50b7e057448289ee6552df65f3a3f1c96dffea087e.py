import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_store_kernel(
    x_ptr, mean_ptr, inv_std_ptr, weight_ptr, bias_ptr, out_ptr,
    C_in, c_out_offset, num_spatial, N,
    BLOCK: tl.constexpr,
):
    # One program per channel; loop over the batch dimension and spatial tiles.
    c = tl.program_id(0)
    mean = tl.load(mean_ptr + c)
    inv_std = tl.load(inv_std_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    for n in range(0, N):
        in_base = (n * C_in + c) * num_spatial
        out_base = (n * (c_out_offset + C_in) + (c_out_offset + c)) * num_spatial
        for i in range(0, tl.cdiv(num_spatial, BLOCK)):
            offs = i * BLOCK + tl.arange(0, BLOCK)
            mask = offs < num_spatial
            x = tl.load(x_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean) * inv_std * w + b
            tl.store(out_ptr + out_base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        out = torch.empty(
            (N, self.num_features1 + self.num_features2, H, W),
            device=x1.device, dtype=x1.dtype,
        )
        m1, s1 = self._bn_params(self.bn1, x1)
        m2, s2 = self._bn_params(self.bn2, x2)

        BLOCK = 1024
        _bn_normalize_store_kernel[(self.num_features1,)](
            x1, m1, s1, self.bn1.weight, self.bn1.bias, out,
            self.num_features1, 0, num_spatial, N, BLOCK=BLOCK,
        )
        _bn_normalize_store_kernel[(self.num_features2,)](
            x2, m2, s2, self.bn2.weight, self.bn2.bias, out,
            self.num_features2, self.num_features1, num_spatial, N, BLOCK=BLOCK,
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
