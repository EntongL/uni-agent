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
    is_first = c_out < C1
    c = tl.where(is_first, c_out, c_out - C1)
    mean = tl.where(is_first, tl.load(mean1_ptr + c), tl.load(mean2_ptr + c))
    inv_std = tl.where(is_first, tl.load(inv_std1_ptr + c), tl.load(inv_std2_ptr + c))
    w = tl.where(is_first, tl.load(weight1_ptr + c), tl.load(weight2_ptr + c))
    b = tl.where(is_first, tl.load(bias1_ptr + c), tl.load(bias2_ptr + c))
    C_in = tl.where(is_first, C1, C2)
    for n in range(0, N):
        in_base = (n * C_in + c) * num_spatial
        out_base = (n * (C1 + C2) + c_out) * num_spatial
        for i in range(0, tl.cdiv(num_spatial, BLOCK)):
            offs = i * BLOCK + tl.arange(0, BLOCK)
            mask = offs < num_spatial
            x1v = tl.load(x1_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
            x2v = tl.load(x2_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
            x = tl.where(is_first, x1v, x2v)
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
        C1 = self.num_features1
        C2 = self.num_features2
        out = torch.empty(
            (N, C1 + C2, H, W), device=x1.device, dtype=x1.dtype,
        )

        if self.training:
            m1 = x1.detach().mean(dim=(0, 2, 3)).to(torch.float32).contiguous()
            v1 = x1.detach().var(dim=(0, 2, 3), unbiased=False).to(torch.float32)
            s1 = (1.0 / torch.sqrt(v1 + self.bn1.eps)).contiguous()
            m2 = x2.detach().mean(dim=(0, 2, 3)).to(torch.float32).contiguous()
            v2 = x2.detach().var(dim=(0, 2, 3), unbiased=False).to(torch.float32)
            s2 = (1.0 / torch.sqrt(v2 + self.bn2.eps)).contiguous()
        else:
            m1 = self.bn1.running_mean.to(torch.float32).contiguous()
            s1 = (1.0 / torch.sqrt(self.bn1.running_var.to(torch.float32) + self.bn1.eps)).contiguous()
            m2 = self.bn2.running_mean.to(torch.float32).contiguous()
            s2 = (1.0 / torch.sqrt(self.bn2.running_var.to(torch.float32) + self.bn2.eps)).contiguous()

        BLOCK = 1024
        _bn_cat_kernel[(C1 + C2,)](
            x1, x2,
            m1, s1, self.bn1.weight, self.bn1.bias,
            m2, s2, self.bn2.weight, self.bn2.bias,
            out,
            C1, C2, num_spatial, N,
            BLOCK=BLOCK,
        )
        return out
