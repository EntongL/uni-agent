import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, SC, OUT,
                      HW, CHW, C, W,
                      BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_wc = tl.program_id(2)

    # each program handles a fixed (b, h) and a contiguous tile of w of width BLOCK_W
    # accumulate mean over the C feature planes (strided by HW)
    b0 = pid_b * CHW
    w0 = pid_wc * BLOCK_W

    offs_w = w0 + tl.arange(0, BLOCK_W)
    base_row = b0 + pid_h * W + offs_w  # offset within one plane at fixed b

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for c in tl.range(C):
        v = tl.load(X + c * HW + base_row).to(tl.float32)
        acc += v
    mean = acc / (C.to(tl.float32))

    s = tl.load(SC)
    out = mean.to(X.dtype.element_ty) * s.to(X.dtype.element_ty)

    # out shape [B,1,H,W]; offset = b*H*W + h*W + w
    out_off = pid_b * HW + pid_h * W + offs_w
    tl.store(OUT + out_off, out)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        CHW = C * H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        sc = self.scalar_tensor.to(device=x.device, dtype=x.dtype)

        BW = 64
        grid = (B, H, W // BW)
        _mean_dim1_kernel[grid](x, sc, out, HW, CHW, C, W, BLOCK_W=BW)
        return out
