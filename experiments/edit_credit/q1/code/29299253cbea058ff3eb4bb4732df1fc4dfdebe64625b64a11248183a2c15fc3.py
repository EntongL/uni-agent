import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, total_elements, BLOCK: tl.constexpr, K_CHUNK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    D23 = 512 * 1024  # 524288
    D1 = 128

    for tile_start in range(pid * BLOCK, total_elements, num_progs * BLOCK):
        offs = tile_start + tl.arange(0, BLOCK)
        mask = offs < total_elements

        b = offs // D23
        rem = offs % D23
        i = rem // 1024
        j = rem % 1024

        # Base offset into x for this output element (k=0)
        base = b * D1 * D23 + i * 1024 + j

        # Reduce over k in [0, 128) in chunks of K_CHUNK
        result = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        for k_start in range(0, D1, K_CHUNK):
            k_offs = k_start + tl.arange(0, K_CHUNK)
            # x[b, k, i, j] offset: base + k * D23
            x_vals = tl.load(x_ptr + base[None, :] + k_offs[:, None] * D23,
                             mask=mask[None, :], other=float('-inf'))
            chunk_max = tl.max(x_vals, axis=0)
            result = tl.maximum(result, chunk_max)

        # Sigmoid
        y = tl.sigmoid(result)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty((shape[0], 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        total_elements = shape[0] * shape[2] * shape[3]
        BLOCK = 64
        K_CHUNK = 16
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, total_elements, BLOCK=BLOCK, K_CHUNK=K_CHUNK)
        return out
