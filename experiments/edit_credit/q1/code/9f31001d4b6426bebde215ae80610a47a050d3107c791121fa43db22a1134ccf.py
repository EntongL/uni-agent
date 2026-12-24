import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, mean_ptr, rstd_ptr, N, num_spatial,
    BLOCK: tl.constexpr,
):
    # One program per channel. Compute mean and rstd over N * num_spatial.
    c = tl.program_id(0)
    total = N * num_spatial
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    ss = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, tl.cdiv(total, BLOCK)):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + c * total + offs, mask=mask, other=0.0).to(tl.float32)
        s += x
        ss += x * x
    s_sum = tl.sum(s)
    ss_sum = tl.sum(ss)
    mean = s_sum / total
    var = ss_sum / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    tl.store(mean_ptr + c, mean)
    tl.store(rstd_ptr + c, rstd)


@triton.jit
def _bn_apply_kernel(
    x_ptr, mean_ptr, rstd_ptr, weight_ptr, bias_ptr, out_ptr,
    C_in, c_out_offset, num_spatial,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // C_in
    c = pid % C_in
    in_base = (n * C_in + c) * num_spatial
    out_base = (n * (c_out_offset + C_in) + (c_out_offset + c)) * num_spatial
    mean = tl.load(mean_ptr + c)
    rstd = tl.load(rstd_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    for i in range(0, tl.cdiv(num_spatial, BLOCK)):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < num_spatial
        x = tl.load(x_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + b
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
        num_spatial = x1.shape[2] * x1.shape[3]
        out = torch.empty(
            (N, self.num_features1 + self.num_features2,
             x1.shape[2], x1.shape[3]),
            device=x1.device, dtype=x1.dtype,
        )
        BLOCK = 1024
        mean1 = torch.empty(self.num_features1, device=x1.device, dtype=torch.float32)
        rstd1 = torch.empty(self.num_features1, device=x1.device, dtype=torch.float32)
        mean2 = torch.empty(self.num_features2, device=x1.device, dtype=torch.float32)
        rstd2 = torch.empty(self.num_features2, device=x1.device, dtype=torch.float32)

        _bn_stats_kernel[(self.num_features1,)](
            x1, mean1, rstd1, N, num_spatial, BLOCK=BLOCK,
        )
        _bn_stats_kernel[(self.num_features2,)](
            x2, mean2, rstd2, N, num_spatial, BLOCK=BLOCK,
        )
        _bn_apply_kernel[(N * self.num_features1,)](
            x1, mean1, rstd1, self.bn1.weight, self.bn1.bias, out,
            self.num_features1, 0, num_spatial, BLOCK=BLOCK,
        )
        _bn_apply_kernel[(N * self.num_features2,)](
            x2, mean2, rstd2, self.bn2.weight, self.bn2.bias, out,
            self.num_features2, self.num_features1, num_spatial, BLOCK=BLOCK,
        )
        return out
