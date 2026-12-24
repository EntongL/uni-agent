import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr,
    mean1_ptr, inv_std1_ptr, weight1_ptr, bias1_ptr,
    mean2_ptr, inv_std2_ptr, weight2_ptr, bias2_ptr,
    out_ptr,
    C1, C2, num_spatial, N,
    BLOCK: tl.constexpr,
):
    # One program per output channel of the concatenated result.
    c_out = tl.program_id(0)
    if c_out < C1:
        c = c_out
        mean = tl.load(mean1_ptr + c)
        inv_std = tl.load(inv_std1_ptr + c)
        w = tl.load(weight1_ptr + c)
        b = tl.load(bias1_ptr + c)
        src_ptr = x1_ptr
        C_in = C1
        c_in = c
    else:
        c = c_out - C1
        mean = tl.load(mean2_ptr + c)
        inv_std = tl.load(inv_std2_ptr + c)
        w = tl.load(weight2_ptr + c)
        b = tl.load(bias2_ptr + c)
        src_ptr = x2_ptr
        C_in = C2
        c_in = c
    for n in range(0, N):
        in_base = (n * C_in + c_in) * num_spatial
        out_base = (n * (C1 + C2) + c_out) * num_spatial
        for i in range(0, tl.cdiv(num_spatial, BLOCK)):
            offs = i * BLOCK + tl.arange(0, BLOCK)
            mask = offs < num_spatial
            x = tl.load(src_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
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
        _bn_cat_kernel[(self.num_features1 + self.num_features2,)](
            x1, x2,
            m1, s1, self.bn1.weight, self.bn1.bias,
            m2, s2, self.bn2.weight, self.bn2.bias,
            out,
            self.num_features1, self.num_features2, num_spatial, N,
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
