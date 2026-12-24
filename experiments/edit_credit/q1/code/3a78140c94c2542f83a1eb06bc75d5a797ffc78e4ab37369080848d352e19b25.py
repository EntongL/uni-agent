import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, mean_ptr, var_ptr,
    C, HW, N,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    # Each program handles one channel, sums over all N*HW elements
    base = c * HW
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for n in range(0, N):
        offset = n * C * HW + base
        for off in tl.range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            vals = tl.load(x_ptr + offset + idx, mask=mask, other=0.0).to(tl.float32)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)
    count = N * HW
    mean = total / count
    var = total_sq / count - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _apply_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    mean1_ptr, var1_ptr, w1_ptr, b1_ptr,
    mean2_ptr, var2_ptr, w2_ptr, b2_ptr,
    C1, C2, HW, N,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    C_total = C1 + C2
    base_out = (n * C_total + c) * HW

    if c < C1:
        base_in = (n * C1 + c) * HW
        mean = tl.load(mean1_ptr + c)
        var = tl.load(var1_ptr + c)
        w = tl.load(w1_ptr + c)
        b = tl.load(b1_ptr + c)
        invstd = 1.0 / tl.sqrt(var + EPS)
        for off in tl.range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            vals = tl.load(x1_ptr + base_in + idx, mask=mask, other=0.0)
            result = (vals - mean) * invstd * w + b
            tl.store(out_ptr + base_out + idx, result, mask=mask)
    else:
        c2 = c - C1
        base_in = (n * C2 + c2) * HW
        mean = tl.load(mean2_ptr + c2)
        var = tl.load(var2_ptr + c2)
        w = tl.load(w2_ptr + c2)
        b = tl.load(b2_ptr + c2)
        invstd = 1.0 / tl.sqrt(var + EPS)
        for off in tl.range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            vals = tl.load(x2_ptr + base_in + idx, mask=mask, other=0.0)
            result = (vals - mean) * invstd * w + b
            tl.store(out_ptr + base_out + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        C_total = C1 + C2
        out = torch.empty((N, C_total, H, W), dtype=x1.dtype, device=x1.device)

        mean1 = torch.empty(C1, dtype=torch.float32, device=x1.device)
        var1 = torch.empty(C1, dtype=torch.float32, device=x1.device)
        mean2 = torch.empty(C2, dtype=torch.float32, device=x1.device)
        var2 = torch.empty(C2, dtype=torch.float32, device=x1.device)

        # Compute stats in Triton
        _bn_stats_kernel[(C1,)](x1, mean1, var1, C1, HW, N, BLOCK=1024)
        _bn_stats_kernel[(C2,)](x2, mean2, var2, C2, HW, N, BLOCK=1024)

        # Apply BN + cat in Triton
        grid = (N, C_total)
        _apply_cat_kernel[grid](
            x1, x2, out,
            mean1, var1, self.weight1, self.bias1,
            mean2, var2, self.weight2, self.bias2,
            C1, C2, HW, N, EPS=1e-5, BLOCK=1024,
        )
        return out
