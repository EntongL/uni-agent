import torch
import triton
import triton.language as tl


@triton.jit
def _sum2d_kernel(X, OUT, R, C,
                  DIM: tl.constexpr,
                  BR: tl.constexpr, BC: tl.constexpr):
    if DIM == 0:
        pid_c = tl.program_id(0)
        offs_c = pid_c * BC + tl.arange(0, BC)
        offs_r = tl.arange(0, BR)
        cm = offs_c < C
        acc = tl.zeros((BC,), dtype=X.dtype.element_ty)
        for r0 in range(0, R, BR):
            rr = r0 + offs_r
            ptrs = X + rr[:, None] * C + offs_c[None, :]
            x = tl.load(ptrs, mask=(rr[:, None] < R) & (cm[None, :]), other=0.0)
            acc += tl.sum(x, axis=0)
        tl.store(OUT + offs_c, acc, mask=cm)
    else:
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_r = pid_r * BR + tl.arange(0, BR)
        offs_c = pid_c * BC + tl.arange(0, BC)
        rm = offs_r < R
        cm = offs_c < C
        acc = tl.zeros((BR,), dtype=X.dtype.element_ty)
        for c0 in range(0, C, BC):
            cc = c0 + offs_c
            ptrs = X + offs_r[:, None] * C + cc[None, :]
            x = tl.load(ptrs, mask=(rm[:, None] & (cm[None, :])), other=0.0)
            acc += tl.sum(x, axis=1)
        tl.store(OUT + offs_r, acc, mask=rm)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        R = x.size(0)
        C = x.numel() // R
        DIM = self.dim
        if DIM == 0:
            out = torch.empty((C,), dtype=x.dtype, device=x.device)
            BR, BC = 64, 128
            grid = (triton.cdiv(C, BC),)
        else:
            out = torch.empty((R,), dtype=x.dtype, device=x.device)
            BR, BC = 64, 64
            grid = (triton.cdiv(R, BR), triton.cdiv(C, BC))
        _sum2d_kernel[grid](x, out, R, C, DIM=DIM, BR=BR, BC=BC)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
