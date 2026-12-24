import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Out,
                           M, Sout,
                           BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_so = tl.program_id(1)

    offs_so = tl.arange(0, BLOCK_SIZE)
    mask_so = offs_so < Sout

    # avg_pool1d(kernel_size=2, stride=2): out[m, j] = mean(mish(x[m, 2j]), mish(x[m, 2j+1]))
    # with 2*Sout == S, every (2j, 2j+1) pair is in-bounds, so only the row mask is needed.
    base = pid_m * (2 * Sout) + 2 * (pid_so * BLOCK_SIZE)

    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    for it in tl.static_range(2):
        offs_s = base + it + offs_so
        v = tl.load(X + offs_s, mask=mask_so, other=0.0)
        # mish = x * sigmoid(x); sigmoid = 1 / (1 + exp(-x)).
        # tl.math.exp lowers to the math.exp intrinsic which honors float64,
        # matching torch F.mish for double inputs.
        sig = 1.0 / (1.0 + tl.math.exp(-v))
        acc += v * sig

    acc = acc * 0.5

    offs_out = pid_m * Sout + pid_so * BLOCK_SIZE + offs_so
    tl.store(Out + offs_out, acc, mask=mask_so)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, S = x.shape
        Sout = S // 2
        x = x.contiguous()
        out = torch.empty((M, Sout), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        grid = (M, triton.cdiv(Sout, BLOCK_SIZE))
        _mish_avgpool1d_kernel[grid](x, out, M, Sout, BLOCK_SIZE=BLOCK_SIZE)
        return out
