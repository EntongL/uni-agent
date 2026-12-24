import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    src_ptr, dst_ptr,
    R, D1, D2, D3,
    BLOCK_SIZE: tl.constexpr,
):
    # x: [D1, D2, D3]; out: [R*D1, D2, D3]
    # out[i, a, b] = x[i // R, a, b]
    pid = tl.program_id(0)
    total = R * D1 * D2 * D3

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decompose linear out index
    idx_i = offs // (D2 * D3)        # output row i
    idx_rest = offs % (D2 * D3)
    idx_a = idx_rest // D3
    idx_b = idx_rest % D3

    src_i = idx_i // R
    src_idx = (src_i * D2 + idx_a) * D3 + idx_b

    val = tl.load(src_ptr + src_idx, mask=mask)
    tl.store(dst_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x0 = x.contiguous()
        nd = x.dim()

        if nd == 4:
            D1, D2, D3 = x0.shape[0], x0.shape[1], x0.shape[2] * x0.shape[3]
            out_shape = (D1 * R, x0.shape[1], x0.shape[2], x0.shape[3])
        elif nd == 3:
            D1, D2, D3 = x0.shape[0], x0.shape[1], x0.shape[2]
            out_shape = (D1 * R, x0.shape[1], x0.shape[2])
        elif nd == 2:
            D1, D2, D3 = x0.shape[0], x0.shape[1], 1
            out_shape = (D1 * R, x0.shape[1])
        else:
            D1, D2, D3 = x0.numel() // (x0.shape[0]), 1, 1
            D1 = x0.shape[0]
            D2 = 1
            D3 = 1
            out_shape = (D1 * R, x0.numel() // D1)

        total = R * D1 * D2 * D3
        src_flat = x0.reshape(-1)
        dst_flat = torch.empty((total,), device=x0.device, dtype=x0.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](
            src_flat, dst_flat, R, D1, D2, D3,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return dst_flat.reshape(out_shape)
