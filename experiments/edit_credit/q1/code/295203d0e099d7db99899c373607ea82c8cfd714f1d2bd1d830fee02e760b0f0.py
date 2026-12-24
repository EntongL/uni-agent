import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, N, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (H * W)
    hw = pid % (H * W)
    h = hw // W
    w = hw % W
    base = x_ptr + (n * C + h * W + w)
    total = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for c in range(0, C):
        total += tl.load(base + c * (H * W))
    mean = total / C
    result = mean == float('-inf')
    tl.store(out_ptr + (n * H + h) * W + w, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, H, W), dtype=torch.bool, device=x.device)
        grid = (N * H * W,)
        _mean_isneginf_kernel[grid](x, out, N, C, H, W, BLOCK=1)
        return out
