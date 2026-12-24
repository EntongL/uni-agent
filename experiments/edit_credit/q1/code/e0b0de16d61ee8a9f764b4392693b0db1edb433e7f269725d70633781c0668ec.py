import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    x_ptr, mean_ptr, rstd_ptr,
    C, N, HW,
    BLOCK: tl.constexpr,
):
    # One program per channel. Reduce over all N*HW elements.
    c = tl.program_id(0)
    total_elements = N * HW
    base = c * total_elements

    total = tl.zeros([BLOCK], dtype=tl.float32)
    total_sq = tl.zeros([BLOCK], dtype=tl.float32)

    for off in tl.range(0, total_elements, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elements
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += vals
        total_sq += vals * vals

    mean = tl.sum(total) / total_elements
    var = tl.sum(total_sq) / total_elements - mean * mean
    rstd = tl.rsqrt(var + 1e-5)

    tl.store(mean_ptr + c, mean)
    tl.store(rstd_ptr + c, rstd)


@triton.jit
def _bn_apply_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr, mean_ptr, rstd_ptr,
    C_in, C_total, out_c_offset, N, HW,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    base_in = (n * C_in + c) * HW
    base_out = (n * C_total + out_c_offset + c) * HW

    mean = tl.load(mean_ptr + c)
    rstd = tl.load(rstd_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    for off in tl.range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        vals = tl.load(x_ptr + base_in + idx, mask=mask, other=0.0).to(tl.float32)
        normed = (vals - mean) * rstd * w + b
        tl.store(out_ptr + base_out + idx, normed.to(out_ptr.dtype.element_ty), mask=mask)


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
        rstd1 = torch.empty(C1, dtype=torch.float32, device=x1.device)
        mean2 = torch.empty(C2, dtype=torch.float32, device=x2.device)
        rstd2 = torch.empty(C2, dtype=torch.float32, device=x2.device)

        BLOCK_REDUCE = 4096
        BLOCK_APPLY = 1024

        # Reduce: compute mean and rstd per channel over (N, HW)
        _bn_reduce_kernel[(C1,)](
            x1, mean1, rstd1, C1, N, HW, BLOCK=BLOCK_REDUCE,
        )
        _bn_reduce_kernel[(C2,)](
            x2, mean2, rstd2, C2, N, HW, BLOCK=BLOCK_REDUCE,
        )

        # Apply: normalize and write to output
        grid1 = (N, C1)
        _bn_apply_kernel[grid1](
            x1, out, self.weight1, self.bias1, mean1, rstd1,
            C1, C_total, 0, N, HW, BLOCK=BLOCK_APPLY,
        )
        grid2 = (N, C2)
        _bn_apply_kernel[grid2](
            x2, out, self.weight2, self.bias2, mean2, rstd2,
            C2, C_total, C1, N, HW, BLOCK=BLOCK_APPLY,
        )

        return out
