import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_cat_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    C_in, C_total, out_c_offset, HW,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    # Input base offset: (n, c) in x of shape (N, C_in, HW)
    base_in = (n * C_in + c) * HW
    # Output base offset: (n, out_c_offset + c) in out of shape (N, C_total, HW)
    base_out = (n * C_total + out_c_offset + c) * HW

    # Compute mean and variance over HW elements.
    total = 0.0
    total_sq = 0.0
    for off in tl.range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        vals = tl.load(x_ptr + base_in + idx, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / HW
    var = total_sq / HW - mean * mean
    rstd = tl.rsqrt(var + 1e-5)

    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    for off in tl.range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        vals = tl.load(x_ptr + base_in + idx, mask=mask, other=0.0)
        normed = (vals - mean) * rstd * w + b
        tl.store(out_ptr + base_out + idx, normed, mask=mask)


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

        BLOCK_HW = 1024

        # Normalize x1 and write into out[:, 0:C1, :, :]
        grid1 = (N, C1)
        _bn_normalize_cat_kernel[grid1](
            x1, out, self.weight1, self.bias1,
            C1, C_total, 0, HW, BLOCK_HW=BLOCK_HW,
        )

        # Normalize x2 and write into out[:, C1:C1+C2, :, :]
        grid2 = (N, C2)
        _bn_normalize_cat_kernel[grid2](
            x2, out, self.weight2, self.bias2,
            C2, C_total, C1, HW, BLOCK_HW=BLOCK_HW,
        )

        return out
