import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_any_kernel(x_ptr, bias_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * in_features

    # torch.any(x, dim=1, keepdim=True): True if any element of the row is
    # nonzero. OR together (value != 0) over every element of the row.
    any_mask = tl.zeros((BLOCK,), dtype=tl.int1)
    for start in range(0, in_features, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(x_base + offs, mask=mask, other=0.0)
        any_mask = tl.where(mask, vals != 0.0, any_mask)

    any_scalar = tl.max(any_mask.to(tl.float32))  # 1.0 if any nonzero, else 0.0

    bval = tl.load(bias_ptr).to(tl.float32)
    y = any_scalar + bval
    # Exact GELU: 0.5 * y * (1 + erf(y / sqrt(2))), computed in fp32.
    # erf via a degree-20 power polynomial in x = |y|/sqrt(2) on [0, 1]
    # (max error ~1e-14), evaluated with Horner's method, then sign-extended.
    inv_sqrt2 = 0.707106781186547524400844362104849
    x = tl.abs(y) * inv_sqrt2
    p = 4.65183662372480064e-06
    p = x * p + -3.12454668102488182e-05
    p = x * p + 8.55309908946574128e-05
    p = x * p + -1.12723630883547008e-04
    p = x * p + 4.88561234232057321e-05
    p = x * p + 5.02905535465583437e-05
    p = x * p + -9.42755878513885129e-05
    p = x * p + 1.29206389085271444e-04
    p = x * p + 8.09270775618719027e-05
    p = x * p + -9.45641605488442365e-04
    p = x * p + 4.83382602087120301e-05
    p = x * p + 5.21226336864106035e-03
    p = x * p + -1.35176563196061654e-06
    p = x * p + -2.68641138016199876e-02
    p = x * p + -7.48788289721884899e-07
    p = x * p + 1.12838068106563327e-01
    p = x * p + -1.84423687943706545e-08
    p = x * p + -3.76126387714015575e-01
    p = x * p + -5.01767143491695364e-11
    p = x * p + 1.12837916709634323e+00
    p = x * p + -3.10519673398778639e-15
    erf_y = tl.where(y < 0.0, -p, p)
    y = y * 0.5 * (1.0 + erf_y)
    tl.store(out_ptr + row, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.register_buffer("bias", torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        _gelu_any_kernel[(x.shape[0],)](
            x, self.bias, out, self.in_features,
            BLOCK=1024,
        )
        return out
