import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, N, C, H, W, BLOCK: tl.constexpr):
    # x: [B, C, H, W] -> permute (0,2,3,1) -> [B, H, W, C]
    # out[b, h, w, c] = perm[b, h, w, c] ^ perm[b, (h+1)%H, w, c]
    total = N * H * W
    for base in range(0, total, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        h_next = (h + 1) % H
        for c in tl.static_range(3):
            in_off = (b * C + c) * (H * W) + h * W + w
            val = tl.load(x_ptr + in_off, mask=mask, other=0)
            in_off_n = (b * C + c) * (H * W) + h_next * W + w
            val_n = tl.load(x_ptr + in_off_n, mask=mask, other=0)
            res = val ^ val_n
            out_off = idx * C + c
            tl.store(out_ptr + out_off, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](x, out, N, C, H, W, BLOCK=1024)
        return out
