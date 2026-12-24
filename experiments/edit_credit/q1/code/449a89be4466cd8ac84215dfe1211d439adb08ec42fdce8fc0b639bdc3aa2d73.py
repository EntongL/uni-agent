import torch
import triton
import triton.language as tl


@triton.jit
def _mean_isneginf_kernel(x_ptr, out_ptr, C, HW):
    # x is (N, C, H, W) contiguous; mean over dim=1 (C); output (N, H, W)
    pid = tl.program_id(0)  # index into (N*H*W)
    n = pid // HW
    hw = pid % HW
    base = n * C * HW + hw
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for c in range(0, C):
        acc += tl.load(x_ptr + base + c * HW)
    mean = acc / C
    result = (mean == tl.full((), float('-inf'), dtype=mean.dtype))
    tl.store(out_ptr + pid, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_dim):
        super().__init__()
        self.mean_reduction = torch.nn.AvgPool2d(kernel_size=reduction_dim, stride=reduction_dim)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, H, W), dtype=torch.bool, device=x.device)
        grid = (N * HW,)
        _mean_isneginf_kernel[grid](x, out, C, HW)
        return out
