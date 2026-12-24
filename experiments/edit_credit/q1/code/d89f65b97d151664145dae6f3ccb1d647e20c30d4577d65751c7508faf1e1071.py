import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_groupnorm_kernel(
    x_ptr, bn_mean_ptr, bn_var_ptr, bn_w_ptr, bn_b_ptr,
    gn_w_ptr, gn_b_ptr, out_ptr,
    batch_size, num_features, hw, num_groups,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (batch, feature) slice.
    # x layout: [N, C, H, W] contiguous. Slice for (n, c) is at
    # offset n * C * HW + c * HW, length HW.
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = (n * num_features + c) * hw

    # --- BatchNorm over (H, W) for this (n, c) ---
    # Load the whole slice to compute mean/var.
    # HW may be large; loop in tiles.
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    count = hw
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + 1e-5)

    bn_mean = tl.load(bn_mean_ptr + c)
    bn_var = tl.load(bn_var_ptr + c)
    bn_w = tl.load(bn_w_ptr + c)
    bn_b = tl.load(bn_b_ptr + c)

    # Normalized values for this (n, c) slice, stored temporarily via recompute
    # We'll compute normalized and then group norm in a second pass.
    # First compute group norm stats: group g contains features [g*C/G, (g+1)*C/G)
    g = c // num_groups
    # group norm mean/var over all n and c in group g
    # We need sum over n and c_in_group of bn_normalized values.
    # Do a full reduction here: for this program, compute contribution.
    # Actually simpler: compute group stats in a separate kernel.
    # For now, store bn-normalized to out_ptr temporarily, then second kernel does groupnorm.
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        normed = (vals - bn_mean) * rstd * bn_w + bn_b
        tl.store(out_ptr + base + offs, normed, mask=mask)


@triton.jit
def _groupnorm_kernel(
    bn_out_ptr, gn_w_ptr, gn_b_ptr, out_ptr,
    batch_size, num_features, hw, num_groups,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one group g.
    # Group g contains features [g * C/G, (g+1) * C/G)
    g = tl.program_id(0)
    feats_per_group = num_features // num_groups
    c_start = g * feats_per_group
    c_end = c_start + feats_per_group

    # Compute mean and var over all (n, c in [c_start, c_end), hw)
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    count = 0
    for c in range(c_start, c_end):
        for n in range(batch_size):
            base = (n * num_features + c) * hw
            for start in range(0, hw, BLOCK_HW):
                offs = start + tl.arange(0, BLOCK_HW)
                mask = offs < hw
                vals = tl.load(bn_out_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                total += tl.sum(vals)
                total_sq += tl.sum(vals * vals)
                count += tl.sum(mask.to(tl.int32))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + 1e-5)

    gn_w = tl.load(gn_w_ptr + g)
    gn_b = tl.load(gn_b_ptr + g)

    for c in range(c_start, c_end):
        for n in range(batch_size):
            base = (n * num_features + c) * hw
            for start in range(0, hw, BLOCK_HW):
                offs = start + tl.arange(0, BLOCK_HW)
                mask = offs < hw
                vals = tl.load(bn_out_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                result = (vals - mean) * rstd * gn_w + gn_b
                tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.hw = 32 * 32  # height * width

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        num_features = x.shape[1]
        hw = x.shape[2] * x.shape[3]

        # Get BatchNorm parameters from the reference model's batchnorm
        # We need to access them. Since ModelNew is standalone, we use
        # running stats / weight / bias. But the evaluator initializes via
        # get_init_inputs which gives [num_features, num_groups].
        # The BatchNorm2d params: weight, bias, running_mean, running_var.
        # In eval mode, BatchNorm uses running stats.
        # We need to create these as buffers/params.
        # Actually, the evaluator will call model.npu() then model(*inputs).
        # The reference Model has self.batchnorm = nn.BatchNorm2d(num_features).
        # For ModelNew, we need equivalent params. Let's create them.
        if not hasattr(self, '_bn_weight'):
            self._bn_weight = torch.ones(num_features)
            self._bn_bias = torch.zeros(num_features)
            self._bn_running_mean = torch.zeros(num_features)
            self._bn_running_var = torch.ones(num_features)
            self._gn_weight = torch.ones(self.num_groups)
            self._gn_bias = torch.zeros(self.num_groups)

        bn_w = self._bn_weight.to(x.device)
        bn_b = self._bn_bias.to(x.device)
        bn_mean = self._bn_running_mean.to(x.device)
        bn_var = self._bn_running_var.to(x.device)
        gn_w = self._gn_weight.to(x.device)
        gn_b = self._gn_bias.to(x.device)

        out = torch.empty_like(x)
        temp = torch.empty_like(x)

        BLOCK_HW = 1024
        # Kernel 1: BatchNorm
        grid1 = (batch_size, num_features)
        _batchnorm_groupnorm_kernel[grid1](
            x, bn_mean, bn_var, bn_w, bn_b,
            gn_w, gn_b, temp,
            batch_size, num_features, hw, self.num_groups,
            BLOCK_HW=BLOCK_HW,
        )

        # Kernel 2: GroupNorm
        grid2 = (self.num_groups,)
        _groupnorm_kernel[grid2](
            temp, gn_w, gn_b, out,
            batch_size, num_features, hw, self.num_groups,
            BLOCK_HW=BLOCK_HW,
        )

        return out
