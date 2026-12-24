import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(X, OUT, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + base + cols, mask=mask, other=1e30)
    lt = (x < threshold)
    # masked positions contribute True so they do not affect the AND reduction
    lt = tl.where(mask, lt, True)
    all_lt = tl.min(tl.where(lt, 1, 0).to(tl.int32))
    out_val = (all_lt == 1)
    tl.store(OUT + row, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        N = x.shape[1]
        out = torch.empty((batch, 1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _all_lt_kernel[(batch,)](x, out, self.threshold, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
