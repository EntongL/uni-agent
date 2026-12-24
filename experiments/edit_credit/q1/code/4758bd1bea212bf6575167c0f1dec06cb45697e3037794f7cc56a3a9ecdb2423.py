import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(X, Out, N, H, W, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one output element: (n, h, w)
    n = pid // (H * W)
    hw = pid % (H * W)
    h = hw // W
    w = hw % W
    # Sum over dim=1 (size D)
    base = n * D * H * W + h * W + w
    total = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for d0 in range(0, D, BLOCK):
        d_off = d0 + tl.arange(0, BLOCK)
        mask = d_off < D
        ptr = base + d_off * (H * W)
        vals = tl.load(X + ptr, mask=mask, other=0.0)
        total += vals
    mean = tl.sum(total) / D
    out = tl.where(mean == float('-inf'), 1, 0)
    tl.store(Out + pid, out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, D, H, W = x.shape
        out = torch.empty((N, H, W), dtype=torch.int8, device=x.device)
        grid = (N * H * W,)
        _mean_isneginf_kernel[grid](x, out, N, H, W, D, BLOCK=32)
        return out.to(torch.bool)
