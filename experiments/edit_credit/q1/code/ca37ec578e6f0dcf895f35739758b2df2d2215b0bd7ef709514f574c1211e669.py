import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, width, height, k, BLOCK_H: tl.constexpr):
    # Each program handles one (batch, width) slice: finds top-k in the height dim,
    # then we need to nansum over width dim.
    # Actually, let's reconsider the semantics:
    # x shape: (batch, width, height) = (64, 128, 128)
    # topk(x, k=16) operates on last dim (height=128), gives (64, 128, 16)
    # nansum(result, dim=1) sums over width=128, gives (64, 16)
    #
    # So for each batch element b and each output position j in [0,16):
    # out[b, j] = sum over w in [0,128) of the j-th largest value in x[b, w, :]
    #
    # Strategy: one program per batch element.
    # For each of the 128 width positions, find the top-k values in the height dim.
    # Then sum across width positions, element-wise for each rank.
    batch = tl.program_id(0)
    base = batch * width * height

    # Accumulators for the sum of top-k values across width
    # We need to track, for each width position, the top-k values.
    # Then sum across width for each rank.
    #
    # Approach: for each width position w, load x[batch, w, :] (height values),
    # find top-k, and add to accumulators.
    #
    # Since height=128 and k=16, we can load the full height vector.
    acc = tl.zeros((k,), dtype=tl.float32)

    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < height

    for w in range(width):
        vals = tl.load(x_ptr + base + w * height + h_offs, mask=h_mask, other=float('-inf'))
        vals = tl.where(tl.isnan(vals), float('-inf'), vals)
        # Find top-k by repeated max extraction
        for j in tl.range(0, k):
            m = tl.max(vals)
            acc[j] += m
            vals = tl.where(vals == m, float('-inf'), vals)

    # Store result: out[batch, 0:k]
    out_offs = tl.arange(0, k)
    tl.store(out_ptr + batch * k + out_offs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        batch_size, width, height = x.shape
        out = torch.empty(batch_size, self.k, dtype=x.dtype, device=x.device)
        BLOCK_H = triton.next_power_of_2(height)
        _topk_nansum_kernel[(batch_size,)](
            x, out, width, height, self.k, BLOCK_H=BLOCK_H,
        )
        return out
