import torch
import triton
import triton.language as tl


@triton.jit
def _permute_logsumexp_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    total,
    BLOCK_W: tl.constexpr,
):
    # x: [B, C, H, W]
    # out: [B, H, W, C]
    # out[b, h, w, c] = logsumexp over c of x[b, c, h, w]
    HW = H * W
    num_progs = tl.num_programs(0)
    for idx in range(tl.program_id(0), total, num_progs):
        w = idx % W
        hw = idx // W
        h = hw % H
        b = hw // H
        c = tl.arange(0, BLOCK_W)
        mask = c < C
        vals = tl.load(x_ptr + (b * C + c) * HW + h * W + w, mask=mask, other=float('-inf'))
        m = tl.max(vals)
        s = tl.sum(tl.exp(vals - m))
        result = m + tl.log(s)
        tl.store(out_ptr + idx * C + c, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        BLOCK_W = triton.next_power_of_2(C)
        total = B * H * W
        grid = (256,)
        _permute_logsumexp_kernel[grid](
            x, out, B, C, H, W, total,
            BLOCK_W=BLOCK_W,
        )
        return out
