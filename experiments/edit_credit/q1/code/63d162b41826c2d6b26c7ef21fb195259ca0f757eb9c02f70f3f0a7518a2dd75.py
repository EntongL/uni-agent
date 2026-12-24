import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    x_ptr, weight_ptr, bias_ptr, other_ptr, out_ptr,
    batch, num_features, hw,
    eps,
    BLOCK_HW: tl.constexpr,
):
    n_programs = tl.num_programs(0)
    total_bf = batch * num_features

    for base in range(0, total_bf, n_programs):
        bf = base + tl.program_id(0)
        active = bf < total_bf
        b = tl.minimum(bf // num_features, batch - 1)
        f = tl.minimum(bf % num_features, num_features - 1)

        hw_offs = tl.arange(0, BLOCK_HW)
        hw_mask = hw_offs < hw
        x_off = b * num_features * hw + f * hw + hw_offs

        # per-channel stats over the batch for channel f
        sum_x = tl.zeros((), dtype=tl.float32)
        sum_x2 = tl.zeros((), dtype=tl.float32)
        for b_start in range(0, batch, 32):
            b_offs = b_start + tl.arange(0, 32)
            b_mask = b_offs < batch
            xb_off = b_offs[:, None] * num_features * hw + f * hw + hw_offs[None, :]
            xb_mask = b_mask[:, None] & hw_mask[None, :]
            xb = tl.load(x_ptr + xb_off, mask=xb_mask, other=0.0).to(tl.float32)
            sum_x += tl.sum(xb)
            sum_x2 += tl.sum(xb * xb)

        mean = sum_x / (batch * hw)
        var = sum_x2 / (batch * hw) - mean * mean
        rstd = tl.math.rsqrt(var + eps)

        w = tl.load(weight_ptr + f).to(tl.float32)
        bval = tl.load(bias_ptr + f).to(tl.float32)

        x = tl.load(x_ptr + x_off, mask=hw_mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + bval

        oi = tl.load(other_ptr + x_off, mask=hw_mask, other=0).to(tl.int32)
        yi = y.to(tl.int32)
        result = (yi ^ oi).to(tl.float32)

        store_mask = hw_mask & active
        tl.store(out_ptr + x_off, result, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        x = x.contiguous()
        batch, num_features, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)

        weight = self.batch_norm.weight
        bias = self.batch_norm.bias
        eps = self.batch_norm.eps

        BLOCK_HW = 128
        while BLOCK_HW < hw:
            BLOCK_HW *= 2

        grid = (256,)
        _bn_xor_kernel[grid](
            x, weight, bias, self.other, out,
            batch, num_features, hw,
            eps,
            BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
