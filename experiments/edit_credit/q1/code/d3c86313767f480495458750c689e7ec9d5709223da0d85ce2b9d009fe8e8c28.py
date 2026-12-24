import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (H * W)
    hw = pid % (H * W)
    base = X + (n * C + hw) * W
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for c in range(C):
        acc += tl.load(base + c * (H * W))
    result = (acc / C) < float('-inf')
    offs = tl.arange(0, BLOCK)
    tl.store(Out + pid * BLOCK + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]
        out = torch.empty((N, H, W), dtype=torch.bool, device=x.device)
        grid = (N * H * W,)
        _mean_isneginf_kernel[grid](x, out, N, C, H, W, BLOCK=W)
        return out
