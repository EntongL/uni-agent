import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, NCHW, D, C,
                         BLOCK_D: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_d = tl.program_id(0)
    pid_c = tl.program_id(1)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    d_mask = d_offs < D
    c_mask = c_offs < C
    mask = d_mask[:, None] & c_mask[None, :]
    x = tl.load(X + d_offs[:, None] * C + c_offs[None, :],
                mask=mask, other=float('-inf')).to(tl.float32)
    x = tl.math.tanh(x)
    m = tl.max(x, axis=1)
    e = tl.exp(x - m[:, None])
    s = tl.sum(e, axis=1)
    r = (e / s[:, None]).to(Y.dtype.element_ty)
    tl.store(Y + d_offs[:, None] * C + c_offs[None, :], r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        D = H * W
        out = torch.empty_like(x)
        X = x.view(N * C * H * W).view(N * H * W, C)
        Y = out.view(N * C * H * W).view(N * H * W, C)
        BLOCK_D = 8
        BLOCK_C = max(1, triton.next_power_of_2(C))
        _tanh_softmax_kernel[(triton.cdiv(D, BLOCK_D), C)](
            X, Y, N * H * W, D, C, BLOCK_D=BLOCK_D, BLOCK_C=BLOCK_C)
        return out
