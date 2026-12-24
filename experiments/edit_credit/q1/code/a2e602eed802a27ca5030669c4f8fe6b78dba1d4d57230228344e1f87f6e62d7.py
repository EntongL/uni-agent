import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, N, C, W, BLOCK_N: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = X + (pid_n * C + pid_c) * W
    acc = tl.zeros([BLOCK_W], dtype=X.dtype.element_ty)
    for w0 in range(0, W, BLOCK_W):
        offs_w = w0 + tl.arange(0, BLOCK_W)
        mask = offs_w < W
        x = tl.load(base + offs_w, mask=mask, other=0.0)
        acc += tl.cumsum(x, axis=0)
        h = tl.sigmoid(acc)
        y = acc * h
        tl.store(Out + (pid_n * C + pid_c) * W + offs_w, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_W = 256
        grid = (N * H, C)
        _cumsum_mish_kernel[grid](x, out, N, C, W, BLOCK_N=1, BLOCK_W=BLOCK_W)
        return out
