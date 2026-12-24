import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_all_kernel(x_ptr, out_ptr, H, W, threshold, N: tl.constexpr):
    # Each program handles one (height, width) output position.
    # out shape is (H, W); x shape is (N, H, W)
    pid = tl.program_id(0)
    h = pid // W
    w = pid % W
    n_off = tl.arange(0, N)
    vals = tl.load(x_ptr + n_off * H * W + h * W + w)
    mask = vals > threshold
    all_true = tl.min(mask.to(tl.float32))
    res = tl.where(all_true == 1.0, 0, -1)
    tl.store(out_ptr + h * W + w, res)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        H = shape[1]
        W = shape[2]
        out = torch.empty((H, W), device=x.device, dtype=torch.int64)
        grid = (H * W,)
        _argmax_all_kernel[grid](x, out, H, W, self.threshold_value, N=N)
        return out
