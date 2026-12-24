import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _meanvar_kernel(x_ptr, mean_ptr, var_ptr, HW, BLOCK: tl.constexpr):
    bc = tl.program_id(0)
    base = x_ptr + bc * HW
    s = tl.zeros([BLOCK], dtype=x_ptr.dtype)
    sq = tl.zeros([BLOCK], dtype=x_ptr.dtype)
    for i in range(0, HW, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0)
        s += v
        sq += v * v
    mean = tl.sum(s) / HW
    var = tl.sum(sq) / HW - mean * mean
    tl.store(mean_ptr + bc, mean)
    tl.store(var_ptr + bc, var)

@triton.jit
def _bn_prod_kernel(x_ptr, out_ptr, mean_ptr, var_ptr, w_ptr, bias_ptr, HW, W, eps, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    spid = tl.program_id(1)
    base_s = spid * BLOCK
    for i in range(BLOCK):
        s = base_s + i
        if s < HW:
            h = s // W
            w = s - h * W
            prod_val = 1.0
            for c in tl.range(3):
                bc = b * 3 + c
                xval = tl.load(x_ptr + bc * HW + s)
                m = tl.load(mean_ptr + bc)
                v = tl.load(var_ptr + bc)
                wv = tl.load(w_ptr + c)
                bv = tl.load(bias_ptr + c)
                normed = (xval - m) / tl.sqrt(v + eps) * wv + bv
                prod_val *= normed
            tl.store(out_ptr + b * HW + s, prod_val)

class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats)
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        mean_buf = torch.empty(B * C, device=x.device, dtype=x.dtype)
        var_buf = torch.empty(B * C, device=x.device, dtype=x.dtype)
        _meanvar_kernel[(B * C,)](x, mean_buf, var_buf, HW, BLOCK=4096)
        out = torch.empty(B, 1, H, W, device=x.device, dtype=x.dtype)
        BLOCK2 = 256
        grid = (B, triton.cdiv(HW, BLOCK2))
        _bn_prod_kernel[grid](x, out, mean_buf, var_buf, self.bn.weight, self.bn.bias, HW, W, self.eps, BLOCK2)
        return out
