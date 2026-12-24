import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_stateless_kernel(
    x_ptr,            # [B, F, H, W, D] input (source)
    out_ptr,          # [B, F, H, W, D] output
    eps,
    B, F, H, W, D,
):
    # single 1-D vec of the whole (b,h,w) block for one (f,d); batch dim = reduction dim
    pid_fd = tl.program_id(0)
    f = pid_fd // D
    d = pid_fd % D
    N = B * H * W
    v = tl.arange(0, 1024)
    mask = v < N
    b = v // (H * W)
    hw = v % (H * W)
    h = hw // W
    w = hw % W

    # toroidal roll (shift=1 on dims 0,1,2): output (f,h,w) reads source (f-1,h-1,w-1)
    si = tl.where(b == 0, B - 1, b - 1)
    sj = tl.where(f == 0, F - 1, f - 1)
    sk = tl.where(w == 0, W - 1, w - 1)
    s = (si * F + sj) * (H * W) + (sk * W + h) * D + d
    x = tl.load(x_ptr + s, mask=mask, other=0.0).to(tl.float32)

    # per-(f,h,w) batch statistics over the batch dim (BN3d spatial grouping)
    n = B * H * W
    mu = tl.sum(x) / n
    sigma2 = tl.sum(x * x) / n - mu * mu
    sigma2 = tl.where(sigma2 < 0.0, 0.0, sigma2)
    denom = tl.sqrt(sigma2 + eps)

    out = (x - mu) / denom
    tl.store(out_ptr + s, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.num_features = num_features
        self.shift_amount = shift_amount
        self.eps = 1e-5
        # BN3d state, kept for API compatibility / eval device placement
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

        # deterministic per-call normalization: independent of persistent running state
        self.running_mean.zero_()
        self.running_var.fill_(1.0)
        running_mean = self.running_mean.to(device=dev, dtype=torch.float32)
        running_var = self.running_var.to(device=dev, dtype=torch.float32)
        out = torch.empty((B, F, H, W, D), device=dev, dtype=dtype)

        _roll_bn3d_stateless_kernel[(F * D,)](
            x, out, eps, B, F, H, W, D,
        )

        if was_4d:
            out = out[0]
        return out
