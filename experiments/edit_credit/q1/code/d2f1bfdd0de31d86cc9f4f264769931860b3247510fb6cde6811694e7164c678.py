import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (H * W)
    hw = pid % (H * W)
    h = hw // W
    w = hw % W
    base = (n * C * H + h) * W + w
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK):
        offs = c0 + tl.arange(0, BLOCK)
        mask = offs < C
        vals = tl.load(X + (base + offs * (H * W)), mask=mask, other=0.0)
        total += vals
    mean = tl.sum(total) / C
    is_neginf = mean == float('-inf')
    tl.store(Out + pid, is_neginf.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N, C, H, W = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((N, H, W), dtype=torch.bool, device=x.device)
        grid = (N * H * W,)
        _mean_isneginf_kernel[grid](x, out, N, C, H, W, BLOCK=64)
        return out
