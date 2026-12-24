import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, mean_ptr, out_ptr,
    ELEM,  # C * H * W elements per batch
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)

    idx = pid_b * ELEM + tl.arange(0, BLOCK)
    mask = tl.arange(0, BLOCK) < ELEM
    vals = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(vals) / ELEM
    mean += tl.load(mean_ptr)

    tl.store(out_ptr + pid_b, mean)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        elem = C * H * W
        out = torch.empty((B,), device=x.device, dtype=x.dtype)

        _flatten_mean_kernel[(B,)](
            x, self.mean, out,
            elem,
            BLOCK=triton.next_power_of_2(elem),
        )
        return out
