import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, OUT, W, H, W_H, H_W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // W
    c = pid % W

    # Base address as a pointer type (element_ty = float32), offset in elements.
    x_base = tl.cast(X + (b * W_H + c), tl.pointer_type(X.dtype.element_ty))
    out_ptr = tl.cast(OUT + (b * W + c), tl.pointer_type(OUT.dtype.element_ty))

    acc = tl.full((), 1.0, dtype=X.dtype.element_ty)
    for h in range(0, H):
        x = tl.load(x_base + h * H_W)
        # Mish: x * tanh(softplus(x)).
        # softplus(x) = max(x, 0) + ln(1 + exp(-|x|)), computed stably.
        softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
        # tanh(y) = (e^{2y} - 1) / (e^{2y} + 1); here 2*softplus is in [0, ~30].
        e = tl.exp(2.0 * softplus)
        tanh_sp = (e - 1.0) / (e + 1.0)
        acc = acc * (x * tanh_sp)
    tl.store(out_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, W), dtype=x.dtype, device=x.device)
        _mish_prod_kernel[(B * C,)](x, out, W, H, W * H, H, 1)
        return out
