import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W
    base = (n * H + h) * W + w
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    cnt = 0
    for i in range(0, N, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(X + (offs * H + h) * W + w, mask=mask, other=0.0)
        acc += vals
        cnt += tl.sum(mask.to(X.dtype.element_ty))
    mean = acc / cnt
    tl.store(Out + base, (mean == float('-inf')).to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty((n, h, w), dtype=torch.bool, device=x.device)
        grid = (n * h * w,)
        _mean_isneginf_kernel[grid](x, out, c, h, w, BLOCK=32)
        return out
