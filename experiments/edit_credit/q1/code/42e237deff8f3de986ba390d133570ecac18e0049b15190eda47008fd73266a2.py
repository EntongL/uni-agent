import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, c, oh, ow) output element
    pid = tl.program_id(0)

    # Linearize: pid -> (n, c, oh, ow)
    ow = pid % OW
    pid //= OW
    oh = pid % OH
    pid //= OH
    c = pid % C
    n = pid // C

    # Compute input region for this output element
    in_h_start = oh * H // OH
    in_h_end = (oh + 1) * H // OH
    in_w_start = ow * W // OW
    in_w_end = (ow + 1) * W // OW

    # Region size
    rh = in_h_end - in_h_start
    rw = in_w_end - in_w_start

    # Sum over the region using tiled loads
    total = tl.zeros((), dtype=tl.float32)
    for ih in range(0, rh, BLOCK_H):
        for iw in range(0, rw, BLOCK_W):
            h_offsets = ih + tl.arange(0, BLOCK_H)
            w_offsets = iw + tl.arange(0, BLOCK_W)
            h_mask = h_offsets < rh
            w_mask = w_offsets < rw
            mask = h_mask[:, None] & w_mask[None, :]
            ptr = x_ptr + ((n * C + c) * H + in_h_start + h_offsets)[:, None] * W \
                          + (in_w_start + w_offsets)[None, :]
            vals = tl.load(ptr, mask=mask, other=0.0)
            total += tl.sum(vals)

    # Average and apply ReLU
    result = total / (rh * rw)
    result = tl.maximum(result, 0.0)

    # Store to output
    out_idx = ((n * C + c) * OH + oh) * OW + ow
    tl.store(out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH, OW = self.output_size
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        total_elements = N * C * OH * OW

        region_h = H // OH
        region_w = W // OW
        BLOCK_H = min(region_h, 16)
        BLOCK_W = min(region_w, 16)

        grid = (total_elements,)

        _adaptive_avgpool2d_relu_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
