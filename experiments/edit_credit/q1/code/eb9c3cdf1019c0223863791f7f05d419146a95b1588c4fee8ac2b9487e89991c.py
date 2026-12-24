import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out, C, N, H, W, BLOCK_C: tl.constexpr, EPS: tl.constexpr):
    pid = tl.program_id(0)
    Wt = tl.cdiv(W, BLOCK_C)
    batch = pid // (H * Wt)
    rem = pid % (H * Wt)
    h = rem // Wt
    wt = rem % Wt
    cw = wt * BLOCK_C + tl.arange(0, BLOCK_C)
    wmask = cw < W
    base = ((batch * C) + h * W + cw)

    s1 = tl.zeros((BLOCK_C,), dtype=X.dtype.element_ty)
    s2 = tl.zeros((BLOCK_C,), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        val = tl.load(X + c * (H * W) + base, mask=wmask, other=0.0)
        s1 += val
        s2 += val * val

    mean = s1 / C
    m2 = s2 / C - mean * mean
    var = tl.maximum(m2, 0.0)
    std = tl.sqrt(var * (C / (C - 1)) + EPS)

    x0 = tl.load(X + base, mask=wmask, other=0.0)
    out = std + std * x0
    tl.store(Out + base, out, mask=wmask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_C = max(1, triton.next_power_of_2(W))
        grid = (N * H * triton.cdiv(W, BLOCK_C),)
        _std_addcmul_kernel[grid](x, out, C, N, H, W, BLOCK_C=BLOCK_C, EPS=1e-12)
        return out
