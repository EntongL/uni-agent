import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_all_kernel(x_ptr, out_ptr, C, H, W, threshold, N: tl.constexpr):
    # x shape (N, C, H, W) contiguous. all over dim 0 -> (C, H, W)
    # argmax over dim 0 of that -> (H, W)
    # For each (h, w): check all n in [0,N) and all c in [0,C) of x[n,c,h,w] > threshold
    pid = tl.program_id(0)
    h = pid // W
    w = pid % W
    n_off = tl.arange(0, N)
    c_off = tl.arange(0, C)
    # index = ((n*C + c)*H + h)*W + w
    idx = (n_off[:, None] * C + c_off[None, :]) * H * W + h * W + w
    vals = tl.load(x_ptr + idx)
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
        C = shape[1]
        H = shape[2]
        W = shape[3]
        out = torch.empty((H, W), device=x.device, dtype=torch.int64)
        grid = (H * W,)
        _argmax_all_kernel[grid](x, out, C, H, W, self.threshold_value, N=N)
        return out
