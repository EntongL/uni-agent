import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(x_ptr, out_ptr, B, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * C * H * W
    total_tiles = tl.cdiv(total, BLOCK)
    for t in range(pid, total_tiles, nprog):
        idx = t * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # output layout: (b, h, w, c) -> flat = ((b * H + h) * W + w) * C + c
        c = idx % C
        bw = idx // C
        w = bw % W
        bh = bw // W
        h = bh % H
        b = bh // H
        # x is (B, C, H, W): x[b, c, h, w]
        in_idx = ((b * C + c) * H + h) * W + w
        val = tl.load(x_ptr + in_idx, mask=mask, other=0)
        # roll by 1 along dim=1 (h axis in output layout):
        # out[...,h,...] = x[..., (h-1) mod H, ...]
        h_prev = (h + H - 1) % H
        in_idx_prev = ((b * C + c) * H + h_prev) * W + w
        val_prev = tl.load(x_ptr + in_idx_prev, mask=mask, other=0)
        result = val ^ val_prev
        out_idx = ((b * H + h) * W + w) * C + c
        tl.store(out_ptr + out_idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out, B, C, H, W, BLOCK=BLOCK,
        )
        return out
