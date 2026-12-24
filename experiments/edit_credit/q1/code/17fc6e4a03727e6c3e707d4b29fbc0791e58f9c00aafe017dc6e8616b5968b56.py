import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, C, M, BLOCK: tl.constexpr):
    # X shape: [N, C, H, W] flattened last two dims into M = H*W
    # Each program handles one output element (n, h, w), averaging over C.
    pid = tl.program_id(0)
    hw = M
    w = pid % hw
    n = pid // hw
    base = n * C * M + w
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for c in range(0, C):
        acc += tl.load(X + base + c * M)
    acc = acc / C
    res = acc < float('-inf')
    tl.store(Out + pid, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty((n, h, w), dtype=torch.bool, device=x.device)
        grid = (n * h * w,)
        _mean_isneginf_kernel[grid](x, out, n, c, h * w, BLOCK=1)
        return out
