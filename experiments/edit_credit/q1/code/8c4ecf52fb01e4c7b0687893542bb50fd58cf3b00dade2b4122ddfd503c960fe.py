import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    HW = H * W
    total = N * HW
    step = tl.num_programs(0) * BLOCK
    for off in range(pid * BLOCK, total, step):
        idx = tl.ravel(off + tl.arange(0, BLOCK))
        mask = idx < total
        n = idx // HW
        rem = idx % HW
        h = rem // W
        w = rem % W
        base2 = (n * 3 * HW + w)[:, None]
        h_col = h[:, None]
        prev_h = tl.where(h == 0, H - 1, h - 1)
        prev_h_col = prev_h[:, None]
        c = tl.arange(0, 4)
        cmask = c < 3
        src = base2 + c[None, :] * HW + h_col * W
        val = tl.load(x_ptr + src, mask=mask[:, None] & cmask[None, :], other=0)
        prev_src = base2 + c[None, :] * HW + prev_h_col * W
        prev_val = tl.load(x_ptr + prev_src, mask=mask[:, None] & cmask[None, :], other=0)
        result = val ^ prev_val
        out_base2 = ((n * HW + h * W + w) * 3)[:, None]
        out_idx = out_base2 + c[None, :]
        tl.store(out_ptr + out_idx, result, mask=mask[:, None] & cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](x, out, N, H, W, BLOCK=BLOCK)
        return out
