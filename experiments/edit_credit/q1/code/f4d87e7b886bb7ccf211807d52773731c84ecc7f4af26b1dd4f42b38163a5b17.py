import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, Out, C, H, W, BLOCK_C: tl.constexpr, EPS: tl.constexpr):
    # One program handles a batch b, channel c, row h, and a tile of columns.
    # The per-pixel std is computed over all C channels (loop), then the
    # addcmul outputs std_x and std_x * x are written to two output planes.
    pid = tl.program_id(0)
    Wt = tl.cdiv(W, BLOCK_C)
    b = pid // (C * H * Wt)
    rem = pid % (C * H * Wt)
    c = rem // (H * Wt)
    rem2 = rem % (H * Wt)
    h = rem2 // Wt
    wt = rem2 % Wt

    cw = wt * BLOCK_C + tl.arange(0, BLOCK_C)
    wmask = cw < W
    base = ((b * C) + h * W + cw)  # spatial offset within one channel plane

    s1 = tl.zeros((BLOCK_C,), dtype=X.dtype.element_ty)
    s2 = tl.zeros((BLOCK_C,), dtype=X.dtype.element_ty)
    for cc in tl.range(0, C):
        val = tl.load(X + cc * (H * W) + base, mask=wmask, other=0.0)
        s1 += val
        s2 += val * val

    mean = s1 / C
    m2 = s2 / C - mean * mean
    var = tl.maximum(m2, 0.0)
    std = tl.sqrt(var * (C / (C - 1)) + EPS)

    x_c = tl.load(X + c * (H * W) + base, mask=wmask, other=0.0)
    prod = std * x_c

    plane = (b * C + c) * (H * W) + base
    tl.store(Out + plane, std, mask=wmask)
    tl.store(Out + (2 * C * H * W) + plane, prod, mask=wmask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((2, N, C, H, W), device=x.device, dtype=x.dtype)
        BLOCK_C = max(1, triton.next_power_of_2(W))
        grid = (N * C * H * triton.cdiv(W, BLOCK_C),)
        _std_addcmul_kernel[grid](x, out, C, H, W, BLOCK_C=BLOCK_C, EPS=1e-12)
        return out
