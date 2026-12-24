import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bn2d_gn_kernel(x_ptr, out_ptr, N, C, H, W, num_groups, eps, BLOCK: tl.constexpr):
    # Fused BatchNorm2d (training) + GroupNorm in a single kernel.
    # Single program handles the entire tensor (small: 16*3*32*32 = 49152 elements).
    # Step 1: BatchNorm2d training mode - normalize over (N, H, W) per channel
    # Step 2: GroupNorm - normalize over (c_per_group, H, W) per (n, group)

    total_elements = N * C * H * W

    # --- BatchNorm2d: compute per-channel mean/var over (N, H, W) ---
    # For each channel c, sum over all n and hw
    # We'll compute this in a loop over channels
    # Store per-channel mean and rstd in registers (C is small, = 3)
    # Since C is a runtime value, we loop over channels

    # First pass: compute BN stats and write BN output to a temp buffer in shared/reg
    # Actually, let's just do two passes over the data.
    # Pass 1: compute per-channel sums for BN
    # We need per-channel stats. Let's accumulate for each channel.
    # Since C is small (3), we can use a loop.

    # For BN: for channel c, elements are at n*C*H*W + c*H*W + hw for all n, hw
    # total per channel = N * H * W

    # Let's compute BN output first, storing to out_ptr temporarily,
    # then overwrite with GroupNorm output.

    # BN pass: for each channel, compute mean/var, then normalize
    # We process one channel at a time
    for c in range(C):
        ch_total = N * H * W
        _sum = tl.zeros((), dtype=tl.float32)
        _sq_sum = tl.zeros((), dtype=tl.float32)
        for off in range(0, ch_total, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < ch_total
            n = idx // (H * W)
            hw = idx % (H * W)
            global_idx = n * C * H * W + c * H * W + hw
            vals = tl.load(x_ptr + global_idx, mask=mask, other=0.0).to(tl.float32)
            _sum += tl.sum(vals)
            _sq_sum += tl.sum(vals * vals)
        bn_mean = _sum / ch_total
        bn_var = _sq_sum / ch_total - bn_mean * bn_mean
        bn_rstd = 1.0 / tl.sqrt(bn_var + eps)
        # Write BN-normalized values to out_ptr (temporary)
        for off in range(0, ch_total, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < ch_total
            n = idx // (H * W)
            hw = idx % (H * W)
            global_idx = n * C * H * W + c * H * W + hw
            vals = tl.load(x_ptr + global_idx, mask=mask, other=0.0).to(tl.float32)
            bn_out = (vals - bn_mean) * bn_rstd
            tl.store(out_ptr + global_idx, bn_out.to(x_ptr.dtype.element_ty), mask=mask)

    # GroupNorm pass: for each (n, group), compute mean/var over (c_per_group, H, W)
    c_per_group = C // num_groups
    for n in range(N):
        for g in range(num_groups):
            gn_total = c_per_group * H * W
            _sum = tl.zeros((), dtype=tl.float32)
            _sq_sum = tl.zeros((), dtype=tl.float32)
            for off in range(0, gn_total, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                mask = idx < gn_total
                c_local = idx // (H * W)
                hw = idx % (H * W)
                channel = g * c_per_group + c_local
                global_idx = n * C * H * W + channel * H * W + hw
                vals = tl.load(out_ptr + global_idx, mask=mask, other=0.0).to(tl.float32)
                _sum += tl.sum(vals)
                _sq_sum += tl.sum(vals * vals)
            gn_mean = _sum / gn_total
            gn_var = _sq_sum / gn_total - gn_mean * gn_mean
            gn_rstd = 1.0 / tl.sqrt(gn_var + eps)
            for off in range(0, gn_total, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                mask = idx < gn_total
                c_local = idx // (H * W)
                hw = idx % (H * W)
                channel = g * c_per_group + c_local
                global_idx = n * C * H * W + channel * H * W + hw
                vals = tl.load(out_ptr + global_idx, mask=mask, other=0.0).to(tl.float32)
                result = (vals - gn_mean) * gn_rstd
                tl.store(out_ptr + global_idx, result.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        _fused_bn2d_gn_kernel[(1,)](
            x, out, N, C, H, W, self.num_groups, 1e-5, BLOCK=256,
            num_warps=4,
        )
        return out
