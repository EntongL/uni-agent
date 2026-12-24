import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(x == float('-inf'), 1.0, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _adaptive_avgpool2d_kernel(
    x_ptr, out_ptr,
    batch, channels, in_h, in_w, out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel, out_h, out_w) output element
    # by averaging over its input region.
    pid = tl.program_id(0)
    # total outputs = batch * channels * out_h * out_w
    ow = pid % out_w
    oh = (pid // out_w) % out_h
    ch = (pid // (out_w * out_h)) % channels
    b = pid // (out_w * out_h * channels)

    # Compute input region for this output element (adaptive avg pool formula)
    in_h0 = (oh * in_h) // out_h
    in_h1 = ((oh + 1) * in_h) // out_h
    in_w0 = (ow * in_w) // out_w
    in_w1 = ((ow + 1) * in_w) // out_w

    # Sum over the region
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    count = 0
    for h in range(in_h0, in_h1):
        for w in range(in_w0, in_w1):
            idx = ((b * channels + ch) * in_h + h) * in_w + w
            val = tl.load(x_ptr + idx)
            total += tl.full((BLOCK,), val, dtype=tl.float32)
            count += 1

    avg = tl.sum(total) / count
    out_idx = ((b * channels + ch) * out_h + oh) * out_w + ow
    tl.store(out_ptr + out_idx, avg)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        # Step 1: isneginf -> float
        isneginf_out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK1 = 1024
        grid1 = (triton.cdiv(n_elements, BLOCK1),)
        _isneginf_kernel[grid1](x, isneginf_out, n_elements, BLOCK=BLOCK1)

        # Step 2: adaptive avg pool 2d
        batch, channels, in_h, in_w = x.shape
        out_h, out_w = self.output_size
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.float32, device=x.device)
        total_outputs = batch * channels * out_h * out_w
        grid2 = (total_outputs,)
        _adaptive_avgpool2d_kernel[grid2](
            isneginf_out, out,
            batch, channels, in_h, in_w, out_h, out_w,
            BLOCK=1,
        )
        return out
