import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(inp, out, N0, N1, REST, BLK: tl.constexpr):
    # x shape [N0, N1, REST]; flip dims 0 and 1, then clip to [-1, 1]
    # out[i0, i1, r] = clip(x[N0-1-i0, N1-1-i1, r], -1, 1)
    # Each program handles one (i0, i1) pair, processing REST elements.
    pid = tl.program_id(0)
    i1 = pid % N1
    i0 = pid // N1
    j0 = N0 - 1 - i0
    j1 = N1 - 1 - i1
    # source base: inp[j0, j1, :]
    src_base = j0 * N1 * REST + j1 * REST
    dst_base = i0 * N1 * REST + i1 * REST
    offs = tl.arange(0, BLK)
    mask = offs < REST
    vals = tl.load(inp + src_base + offs, mask=mask)
    vals = tl.minimum(tl.maximum(vals, -1.0), 1.0)
    tl.store(out + dst_base + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        n0, n1 = x_shape[0], x_shape[1]
        rest = x_shape[2:].numel() if x.dim() > 2 else 1
        out = torch.empty_like(x)
        # grid: one program per (i0, i1) pair
        grid = (n0 * n1,)
        # BLK must be >= rest and power of 2
        blk = 16
        while blk < rest:
            blk *= 2
        _flip_clip_kernel[grid](x, out, n0, n1, rest, BLK=blk)
        return out
