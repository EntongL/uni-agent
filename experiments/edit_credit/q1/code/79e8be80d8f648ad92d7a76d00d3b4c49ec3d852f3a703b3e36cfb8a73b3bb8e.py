import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    N, C, H, W, TOTAL,
    BLOCK: tl.constexpr,
):
    # x: (N, C, H, W) uint8
    # permuted: (N, H, W, C), permuted[n, h, w, c] = x[n, c, h, w]
    # out = permuted ^ permuted.roll(shifts=1, dims=1)  (roll along H)
    # out[n, h, w, c] = x[n, c, h, w] ^ x[n, c, (h+1)%H, w]
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for idx in range(pid, TOTAL, num_progs):
        n = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        h_next = (h + 1) % H

        c = tl.arange(0, BLOCK)
        mask = c < C
        val = tl.load(x_ptr + ((n * C + c) * H + h) * W + w, mask=mask, other=0)
        val_next = tl.load(x_ptr + ((n * C + c) * H + h_next) * W + w, mask=mask, other=0)
        res = val ^ val_next
        tl.store(out_ptr + ((n * H + h) * W + w) * C + c, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out, N, C, H, W, N * H * W, BLOCK=4,
        )
        return out
