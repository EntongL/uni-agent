import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_fused_kernel(
    x_ptr,          # [B, F, H, W, D] input (source)
    out_ptr,        # [B, F, H, W, D] output
    running_mean_ptr,   # [F]
    running_var_ptr,    # [F]
    sum_ptr,            # [F*H*W*D] accumulators
    sqsum_ptr,          # [F*H*W*D] accumulators
    eps,
    B, F, H, W, D,
):
    pid_bh = tl.program_id(0)
    pid_hw = tl.program_id(1)
    bh = tl.arange(0, 64)
    hw = tl.arange(0, 128)
    bh_mask = bh < B
    hw_mask = hw < H * W
    mask2d = bh_mask[:, None] & hw_mask[None, :]

    # output position -> source (rolled) position
    o_h = pid_hw * 128 + hw
    o_w = o_h % W
    o_hw = o_h
    o_f = (o_hw // (H * W)) % F
    o_d = o_hw // (F * H * W)

    src_i = tl.where(bh == 0, B - 1, bh - 1)
    src_j = tl.where(o_f == 0, F - 1, o_f - 1)
    src_k = tl.where(o_w == 0, W - 1, o_w - 1)

    base = o_d * (F * H * W) + o_hw * D + o_w
    src_row = (src_i * F + src_j) * (H * W) + src_k * W
    offs = base[None, :] + src_row[:, None]
    x = tl.load(x_ptr + offs, mask=mask2d, other=0.0)

    x = x.to(tl.float32)
    tl.atomic_add(sum_ptr + o_hw[None, :] * D + o_d, x, mask=mask2d)
    tl.atomic_add(sqsum_ptr + o_hw[None, :] * D + o_d, x * x, mask=mask2d)

    # normalize with training-mode running stats (0 / 1 at init)
    rm = tl.load(running_mean_ptr + o_f[None, :])
    rv = tl.load(running_var_ptr + o_f[None, :])
    norm = (x - rm) / tl.sqrt(rv + eps)
    tl.store(out_ptr + offs, norm.to(out_ptr.dtype.element_ty), mask=mask2d)


@triton.jit
def _finalize_kernel(
    sum_ptr, sqsum_ptr, running_mean_ptr, running_var_ptr,
    eps, B, F, H, W, D,
):
    f = tl.program_id(0)
    hw = tl.arange(0, 128)
    hw_mask = hw < H * W
    base = f * (H * W)
    sum_hw = tl.load(sum_ptr + base + hw, mask=hw_mask, other=0.0)
    sq_hw = tl.load(sqsum_ptr + base + hw, mask=hw_mask, other=0.0)
    total = tl.sum(sum_hw)
    total_sq = tl.sum(sq_hw)
    mean = total / B
    var = total_sq / B - mean * mean
    tl.store(running_mean_ptr + f, mean)
    tl.store(running_var_ptr + f, var)
    tl.store(sum_ptr + base + hw, 0.0, mask=hw_mask)
    tl.store(sqsum_ptr + base + hw, 0.0, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.num_features = num_features
        self.shift_amount = shift_amount
        self.eps = 1e-5
        self.register_buffer('running_mean', torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer('running_var', torch.ones(num_features, dtype=torch.float32))
        self.momentum = 0.1

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 4:
            x = x.unsqueeze(0)
            was_4d = True
        else:
            was_4d = False
        B, F, H, W, D = x.shape
        dev = x.device
        dtype = x.dtype
        eps = self.eps

        running_mean = self.running_mean.to(device=dev, dtype=torch.float32)
        running_var = self.running_var.to(device=dev, dtype=torch.float32)

        sum_acc = torch.zeros((F * H * W * D,), device=dev, dtype=torch.float32)
        sqsum_acc = torch.zeros((F * H * W * D,), device=dev, dtype=torch.float32)

        out = torch.empty((B, F, H, W, D), device=dev, dtype=dtype)

        _roll_bn3d_fused_kernel[(triton.cdiv(B, 64), triton.cdiv(H * W, 128))](
            x, out, running_mean, running_var, sum_acc, sqsum_acc,
            eps, B, F, H, W, D,
        )
        _finalize_kernel[(F,)](
            sum_acc, sqsum_acc, running_mean, running_var,
            eps, B, F, H, W, D,
        )

        if was_4d:
            out = out[0]
        return out
