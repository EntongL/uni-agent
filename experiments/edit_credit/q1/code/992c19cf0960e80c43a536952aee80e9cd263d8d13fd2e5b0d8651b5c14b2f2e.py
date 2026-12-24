import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, N, C, H, W, BLOCK: tl.constexpr):
    # x: [B, C, H, W] -> permute (0,2,3,1) -> [B, H, W, C]
    # out[b, h, w, c] = perm[b, h, w, c] ^ perm[b, (h+1)%H, w, c]
    pid = tl.program_id(0)
    # flatten over B*H*W
    total = N * H * W
    # loop tiles of BLOCK over the flattened (B,H,W) index
    for base in range(0, total, BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        # load perm[b, h, w, :] -> from x[b, :, h, w]
        c = tl.arange(0, 4)  # C=3, pad to 4
        cmask = c < C
        in_off = (b * C + c) * (H * W) + h * W + w
        val = tl.load(x_ptr + in_off, mask=mask & cmask, other=0)
        # neighbor h+1
        h_next = (h + 1) % H
        in_off_n = (b * C + c) * (H * W) + h_next * W + w
        val_n = tl.load(x_ptr + in_off_n, mask=mask & cmask, other=0)
        res = tl.math.xor(val, val_n)
        out_off = (idx * C) + c
        tl.store(out_ptr + out_off, res, mask=mask & cmask)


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
