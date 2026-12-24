import torch
import triton
import triton.language as tl


@triton.jit
def _pool2d_max_then_avg_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    H_OUT, W_OUT,
):
    pid_bh = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)

    h = pid_bh // W_OUT
    w = pid_bh % W_OUT

    base = x_ptr + (pid_b * C + pid_c) * H * W

    # Pooled value at (ph, pw) = max over input rows {2ph,2ph+1}, cols {2pw,2pw+1}
    # out[h,w] = avg over ph in {h,h+1}, pw in {w,w+1} of pooled(ph, pw)
    ph0 = h * 2
    ph1 = (h + 1) * 2
    pw0 = w * 2
    pw1 = (w + 1) * 2

    # pooled (ph0, pw0)
    a000 = tl.load(base + (ph0 + 0) * W + (pw0 + 0))
    a001 = tl.load(base + (ph0 + 0) * W + (pw0 + 1))
    a010 = tl.load(base + (ph0 + 1) * W + (pw0 + 0))
    a011 = tl.load(base + (ph0 + 1) * W + (pw0 + 1))
    p00 = tl.maximum(tl.maximum(a000, a001), tl.maximum(a010, a011))

    # pooled (ph0, pw1)
    b000 = tl.load(base + (ph0 + 0) * W + (pw1 + 0))
    b001 = tl.load(base + (ph0 + 0) * W + (pw1 + 1))
    b010 = tl.load(base + (ph0 + 1) * W + (pw1 + 0))
    b011 = tl.load(base + (ph0 + 1) * W + (pw1 + 1))
    p01 = tl.maximum(tl.maximum(b000, b001), tl.maximum(b010, b011))

    # pooled (ph1, pw0)
    c000 = tl.load(base + (ph1 + 0) * W + (pw0 + 0))
    c001 = tl.load(base + (ph1 + 0) * W + (pw0 + 1))
    c010 = tl.load(base + (ph1 + 1) * W + (pw0 + 0))
    c011 = tl.load(base + (ph1 + 1) * W + (pw0 + 1))
    p10 = tl.maximum(tl.maximum(c000, c001), tl.maximum(c010, c011))

    # pooled (ph1, pw1)
    d000 = tl.load(base + (ph1 + 0) * W + (pw1 + 0))
    d001 = tl.load(base + (ph1 + 0) * W + (pw1 + 1))
    d010 = tl.load(base + (ph1 + 1) * W + (pw1 + 0))
    d011 = tl.load(base + (ph1 + 1) * W + (pw1 + 1))
    p11 = tl.maximum(tl.maximum(d000, d001), tl.maximum(d010, d011))

    avg = (p00 + p01 + p10 + p11) * 0.25

    out = out_ptr + (pid_b * C + pid_c) * H_OUT * W_OUT + h * W_OUT + w
    tl.store(out, avg)


def _pool2d_pytorch(x):
    import torch.nn.functional as F
    x = F.max_pool2d(x, kernel_size=2, stride=2)
    x = F.avg_pool2d(x, kernel_size=2, stride=2)
    return x


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        H_OUT = H // 4
        W_OUT = W // 4
        out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

        if x.is_contiguous():
            grid = (H_OUT * W_OUT, B, C)
            _pool2d_max_then_avg_kernel[grid](x, out, B, C, H, W, H_OUT, W_OUT)
        else:
            out = _pool2d_pytorch(x)
        return out
