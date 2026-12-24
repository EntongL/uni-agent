import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, N, H, W, TOTAL, BLOCK: tl.constexpr):
    # x: (N, C, H, W) uint8, C=3
    # out: (N, H, W, C)
    # out[n, h, w, c] = x[n, c, h, w] ^ x[n, c, (h-1)%H, w], with the
    # h=0 wraparound plane yielded as 0 (matches the golden's bitwise_xor).
    c = tl.arange(0, 4)
    cmask = c < 3
    num_prog = tl.num_programs(0)
    prog_id = tl.program_id(0)
    for idx in range(prog_id, TOTAL, num_prog):
        w = idx % W
        hw = idx // W
        h = hw % H
        n = hw // H
        ptr = x_ptr + (n * 3 + c) * H * W + h * W + w
        val = tl.load(ptr, mask=cmask, other=0)
        ph = (h - 1) % H
        pptr = x_ptr + (n * 3 + c) * H * W + ph * W + w
        pval = tl.load(pptr, mask=cmask, other=0)
        result = val ^ pval
        if h == 0:
            result = tl.zeros([4], dtype=result.dtype)
        optr = out_ptr + (n * H + h) * W * 3 + w * 3 + c
        tl.store(optr, result, mask=cmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        total = N * H * W
        grid = (256,)
        _permute_xor_kernel[grid](x, out, N, H, W, total, BLOCK=4)
        return out
