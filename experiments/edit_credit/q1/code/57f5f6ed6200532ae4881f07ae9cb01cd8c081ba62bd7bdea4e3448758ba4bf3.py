import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, B, C, W, H: tl.constexpr, BLOCK: tl.constexpr):
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, c, (h-1+H)%H, w]
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    cols = W * C
    h = tl.arange(0, H)[None, :]
    ph = (h - 1 + H) % H
    for b in range(pid, B, num):
        for j0 in range(0, cols, BLOCK):
            j = j0 + tl.arange(0, BLOCK)
            jmask = j < cols
            w = j // C
            c = j % C
            base = (b * C * H * W + c * H * W + w)[:, None]
            cur = tl.load(x_ptr + base + h * W, mask=jmask[:, None], other=0)
            prev = tl.load(x_ptr + base + ph * W, mask=jmask[:, None], other=0)
            oidx = ((b * H + h) * W + w[:, None]) * C + c[:, None]
            tl.store(out_ptr + oidx, cur ^ prev, mask=jmask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_xor_kernel[grid](x, out, B, C, W, H, BLOCK=8)
        return out
