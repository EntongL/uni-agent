import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, B, C, H, W, total, BLOCK: tl.constexpr):
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, c, (h-1+H)%H, w]
    # Each program handles a contiguous run of (w, c) columns; for each column
    # we load the full H vector from x and its H-rolled version.
    # column index j in [0, W*C): w = j // C, c = j % C
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    cols = W * C
    for b in range(pid, B, num):
        for j0 in range(0, cols, BLOCK):
            j = j0 + tl.arange(0, BLOCK)
            jmask = j < cols
            w = j // C
            c = j % C
            # x[b, c, h, w] for all h: base = b*C*H*W + c*H*W + w, stride H*W in h
            base = b * C * H * W + c * H * W + w
            h = tl.arange(0, H)
            cur = tl.load(x_ptr + base + h * W, mask=jmask, other=0)
            # prev h = (h-1+H)%H  -> x[b, c, (h-1+H)%H, w]
            ph = (h - 1 + H) % H
            prev = tl.load(x_ptr + base + ph * W, mask=jmask, other=0)
            # out[b, h, w, c]: index = ((b*H + h)*W + w)*C + c
            oidx = ((b * H + h) * W + w) * C + c
            tl.store(out_ptr + oidx, cur ^ prev, mask=jmask, other=0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        total = B * H * W * C
        grid = (256,)
        _permute_xor_kernel[grid](x, out, B, C, H, W, total, BLOCK=32)
        return out
