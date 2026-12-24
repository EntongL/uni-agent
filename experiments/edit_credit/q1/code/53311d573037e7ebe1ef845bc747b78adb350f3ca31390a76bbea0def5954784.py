import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    N,
    C,
    HW,
    BLOCK_HW: tl.constexpr,
    N_PARAMS,
):
    row = tl.program_id(0)
    x_base = X_ptr + row * C * HW
    w_base = W_ptr
    y_base = Y_ptr + row * C * HW

    # Pass 1: compute PReLU elementwise and accumulate sum of squares.
    ss = tl.zeros((BLOCK_HW,), dtype=X_ptr.dtype.element_ty)
    for hw0 in range(0, HW, BLOCK_HW):
        hw_off = hw0 + tl.arange(0, BLOCK_HW)
        for c in range(C):
            x = tl.load(x_base + c * HW + hw_off)
            if N_PARAMS == 1:
                w = tl.load(w_base)
            else:
                w = tl.load(w_base + c)
            act = tl.where(x > 0, x, w * x)
            tl.store(y_base + c * HW + hw_off, act)
            ss += act * act

    ss = tl.sum(ss)
    inv_norm = 1.0 / tl.sqrt(ss + 1e-12)

    # Pass 2: normalize in place.
    for hw0 in range(0, HW, BLOCK_HW):
        hw_off = hw0 + tl.arange(0, BLOCK_HW)
        for c in range(C):
            act = tl.load(y_base + c * HW + hw_off)
            tl.store(y_base + c * HW + hw_off, act * inv_norm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.register_parameter("weight", nn.Parameter(torch.full((num_parameters,), init)))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        BLOCK_HW = min(1024, triton.next_power_of_2(HW))
        _prelu_norm_kernel[(N,)](
            x, self.weight, y,
            N, C, HW,
            BLOCK_HW=BLOCK_HW,
            N_PARAMS=self.num_parameters,
        )
        return y
