import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, Out, H, W, threshold, BLOCK_HW: tl.constexpr):
    hw = H * W
    base = X + tl.program_id(0) * hw
    all_val = tl.full([1], 1, tl.int32)
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        v = tl.load(base + offs, mask=mask, other=0.0)
        all_val = tl.where(v > threshold, all_val, 0)
    out = tl.where(all_val == 1, 1, 0).to(tl.float32)
    tl.store(Out + tl.program_id(0), out)


@triton.jit
def _argmax_kernel(X, Out, K):
    # X: [K, batch] bool-ish; find first row == 1 along dim 0 for each batch
    # batch is small (16); load whole column per program
    pid = tl.program_id(0)
    col = tl.arange(0, K)
    vals = tl.load(X + col * tl.num_programs(0) + pid, mask=col < K, other=0)
    eq = (vals == 1).to(tl.int32)
    # index of first 1: use cumsum trick
    # find min index where eq==1; if none, 0
    idx = tl.where(eq == 1, col, K)
    result = tl.min(idx)
    tl.store(Out + pid, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        # x: [batch, input_dim, height, width]
        batch, k, h, w = x.shape
        hw = h * w
        bool_buf = torch.empty((k, batch), dtype=torch.float32, device=x.device)
        _all_argmax_kernel[(batch,)](
            x, bool_buf, h, w, self.threshold_value,
            BLOCK_HW=1024,
        )
        out = torch.empty((batch,), dtype=torch.int64, device=x.device)
        _argmax_kernel[(batch,)](bool_buf, out, k)
        return out
