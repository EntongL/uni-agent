import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Out,
                           M, S, Sout,
                           BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_so = tl.program_id(1)

    offs_so = tl.arange(0, BLOCK_SIZE)
    mask_so = offs_so < Sout

    # avg_pool1d kernel_size=2 stride=2: output j = mean(mish(x[2j]), mish(x[2j+1]))
    base = pid_m * S + 2 * (pid_so * BLOCK_SIZE)

    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    for it in range(0, 2):
        offs_s = base + it + offs_so
        m = mask_so & (offs_s < pid_m * S + S)
        v = tl.load(X + offs_s, mask=m, other=0.0)
        # Compute sigmoid in full (double) precision to match torch for float64.
        # tl.sigmoid lowers through libdevice at float32 precision, so use the
        # explicit 1/(1+exp(-x)) form whose exp/div honor the element dtype.
        neg = -v
        e = tl.exp(neg)
        sig = 1.0 / (1.0 + e)
        t = v * sig  # mish = x * sigmoid(x)
        acc += t
        cnt += tl.where(m, 1.0, 0.0)

    cnt = tl.where(cnt == 0, 1.0, cnt)
    acc = acc / cnt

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
        _mish_avgpool1d_kernel[grid](x, out, M, S, Sout, BLOCK_SIZE=BLOCK_SIZE)
        return out
