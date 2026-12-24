import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, r_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float32)
    for offset in range(0, n_elements, BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        base = pid * n_elements
        x_val = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        r_val = tl.load(r_ptr + base + offs, mask=mask, other=0.0)
        diff = x_val - r_val
        absdiff = tl.abs(diff)
        loss = tl.where(absdiff < 1.0, 0.5 * diff * diff, absdiff - 0.5)
        acc += tl.sum(loss, axis=0)
    result = acc / n_elements
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        batch_size = x.shape[0]
        total_cols = x.shape[1]
        n_splits = total_cols // self.split_size
        n_elements = batch_size * self.split_size
        out = torch.empty((n_splits,), device=x.device, dtype=torch.float32)
        # Replicate the reference's exact RNG call pattern: one rand_like per
        # split, in order, so the CUDA Philox stream advances identically.
        x_splits = torch.split(x, self.split_size, dim=1)
        r_parts = []
        for xi in x_splits:
            ri = torch.rand_like(xi)
            r_parts.append(ri)
        r = torch.cat(r_parts, dim=1)
        _smooth_l1_kernel[(n_splits,)](
            x, r, out, n_elements, BLOCK=256)
        return out
