import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_pow_kernel(X, Y, n_elements, EXP_F32, BLOCK_SIZE: tl.constexpr):
    # EXP_F32 is a pointer to a single float32 holding exp_factor (kept f32 to avoid f64 promotion).
    ef = tl.load(EXP_F32)                       # scalar f32
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int32)
    m = offs < n_elements
    xf = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)

    # stable sigmoid in f32 using built-in tl.sigmoid
    sig = tl.sigmoid(xf)                        # f32, in (0,1)

    # pow(sig, ef) via exp(ef*log(sig)); clamp log arg away from 0 in f32
    f32_floor = tl.full((), 1e-30, dtype=tl.float32)
    lg = tl.log(tl.maximum(sig, f32_floor))     # f32
    val = tl.exp(tl.cast(ef, tl.float32) * lg)  # f32

    tl.store(Y + offs, val.to(Y.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, exp_factor):
        super().__init__()
        self.input_size = input_size
        self._ef = float(exp_factor)
        self.exp_factor = float(exp_factor)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        ef_dev = torch.tensor([self._ef], dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_pow_kernel[grid](x, out, n_elements, ef_dev, BLOCK_SIZE=BLOCK_SIZE)
        return out
