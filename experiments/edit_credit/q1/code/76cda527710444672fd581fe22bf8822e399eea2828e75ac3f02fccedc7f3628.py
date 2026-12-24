import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_kernel(
    x_ptr,            # [B, F, H, W, D] input (source)
    out_ptr,          # [B, F, H, W, D] output
    mean_ptr,         # [F*H*W] per-(f,h,w) mean (train batch stats)
    var_ptr,          # [F*H*W] per-(f,h,w) var
    running_mean_ptr, # [F]
    running_var_ptr,  # [F]
    eps,
    B, F, H, W, D,
):
    pid = tl.program_id(0)
    b = tl.arange(0, 64)
    b_mask = b < B
    vec = tl.arange(0, 1024)

    if pid < F * H * W:
        # ---- phase 1: reduce over b and d to get per-(f,h,w) sum / sumsq ----
        hw = pid
        hw_mask = vec < H * W
        valid = b_mask[:, None] & hw_mask[None, :]
        o_w = vec % W
        o_f = (hw // (H * W)) % F
        o_d = hw // (F * H * W)
        src_i = tl.where(b == 0, B - 1, b - 1)
        src_j = tl.where(o_f == 0, F - 1, o_f - 1)
        src_k = tl.where(o_w == 0, W - 1, o_w - 1)
        src = (src_i * F + src_j) * (H * W) + src_k * W
        offs = src[:, None] * D + o_d[None, :] + vec[None, :]
        x = tl.load(x_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        s = tl.sum(x)
        sq = tl.sum(x * x)
        tl.store(mean_ptr + hw + vec, s, mask=hw_mask)
        tl.store(var_ptr + hw + vec, sq, mask=hw_mask)
    else:
        # ---- phase 2: normalize output with computed batch stats ----
        hw = pid - F * H * W
        hw_mask = vec < H * W
        o_w = vec % W
        o_f = (hw // (H * W)) % F
        o_d = hw // (F * H * W)
        src_j = tl.where(o_f == 0, F - 1, o_f - 1)
        src_k = tl.where(o_w == 0, W - 1, o_w - 1)
        src_row = (src_j * (H * W) + src_k) * W
        mean_vec = tl.load(mean_ptr + hw + vec, mask=hw_mask, other=0.0)
        var_vec = tl.load(var_ptr + hw + vec, mask=hw_mask, other=0.0)
        n = B * D
        mu = mean_vec / n
        sigma2 = var_vec / n - mu * mu
        norm = tl.where(sigma2 < 0.0, 0.0, sigma2)
        denom = tl.sqrt(norm + eps)
        rm = tl.load(running_mean_ptr + o_f)
        rv = tl.load(running_var_ptr + o_f)
        inv = 1.0 / denom
        for bb in tl.range(0, B):
            src_i = tl.where(bb == 0, B - 1, bb - 1)
            src = (src_i * F + src_j) * (H * W) + src_k * W
            offs = (src * D + o_d + vec)
            xv = tl.load(x_ptr + offs, mask=hw_mask, other=0.0).to(tl.float32)
            yn = (xv - rm) * inv
            tl.store(out_ptr + offs, yn.to(out_ptr.dtype.element_ty), mask=hw_mask)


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

        HW = H * W
        mean_acc = torch.empty((F * HW,), device=dev, dtype=torch.float32)
        var_acc = torch.empty((F * HW,), device=dev, dtype=torch.float32)
        out = torch.empty((B, F, H, W, D), device=dev, dtype=dtype)

        total_pids = 2 * F * HW
        _roll_bn3d_kernel[(total_pids,)](
            x, out, mean_acc, var_acc, running_mean, running_var,
            eps, B, F, H, W, D,
        )

        if was_4d:
            out = out[0]
        return out
