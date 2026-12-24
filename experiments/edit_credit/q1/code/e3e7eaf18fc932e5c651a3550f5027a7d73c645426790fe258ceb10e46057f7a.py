import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    batch, flat_size,
    BLOCK: tl.constexpr,
):
    # x is (batch, flat_size) after flatten
    # mean over dim=1 -> result shape (batch,)
    pid = tl.program_id(0)
    if pid >= batch:
        return
    base = x_ptr + pid * flat_size
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, flat_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < flat_size
        acc += tl.load(base + idx, mask=mask, other=0.0)
    result = tl.sum(acc) / flat_size + tl.load(mean_ptr)
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        flat_size = x.numel() // batch
        out = torch.empty(batch, device=x.device, dtype=torch.float32)
        grid = (batch,)
        _flatten_mean_kernel[grid](
            x, out, self.mean,
            batch, flat_size,
            BLOCK=1024,
        )
        return out
