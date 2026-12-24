import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_multiply_kernel(
    x_ptr,            # (B, IDIM) source
    idx_ptr,          # (B, J) gather indices, int
    mul_ptr,          # (J,) multiplier (parameter)
    out_ptr,          # (B, J) output
    stride_xb,        # x stride along batch (row length)
    stride_ib,        # indices stride along batch
    stride_ob,        # out stride along batch
    B, J,
    BLOCK_J: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    b_start = pid_b * BLOCK_B
    j_start = pid_j * BLOCK_J

    b_offs = b_start + tl.arange(0, BLOCK_B)
    j_offs = j_start + tl.arange(0, BLOCK_J)

    b_mask = b_offs < B
    j_mask = j_offs < J
    bm = b_mask[:, None]
    jm = j_mask[None, :]
    both = bm & jm

    # Gather indices: (BLOCK_B, BLOCK_J)
    idx = tl.load(idx_ptr + b_offs[:, None] * stride_ib + j_offs[None, :],
                  mask=both, other=0)

    # Source gather: addr = b*stride_xb + idx  -> x[b, idx[b,j]]
    src_addr = b_offs[:, None].to(tl.int64) * stride_xb + idx.to(tl.int64)
    vals = tl.load(x_ptr + src_addr, mask=both, other=0.0)

    # Multiplier broadcast across batch: mul[j]
    mv = tl.load(mul_ptr + j_offs[None, :], mask=jm, other=0.0)

    res = vals * mv

    o_addr = b_offs[:, None] * stride_ob + j_offs[None, :]
    tl.store(out_ptr + o_addr, res, mask=both)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_indices, multiplier_size):
        super().__init__()
        self.batch_size = int(input_size[0])
        self.input_dim = int(input_size[1])
        self.multiplier = nn.Parameter(torch.randn(tuple(multiplier_size)))

    def forward(self, x, indices):
        B = x.shape[0]
        IDIM = x.shape[1]
        J = indices.shape[1]
        dev = x.device

        mult = self.multiplier
        out = torch.empty((B, J), device=dev, dtype=x.dtype)

        # J (num_indices) is small; a single power-of-two block covers the index axis.
        BLOCK_B = 8
        BLOCK_J = triton.next_power_of_2(J)

        x_rowmajor = x.contiguous()
        idx_c = indices.contiguous()

        sx = IDIM          # x row stride
        si = J             # indices row stride
        so = J             # out row stride

        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(J, BLOCK_J))
        _gather_multiply_kernel[grid](
            x_rowmajor, idx_c, mult, out,
            sx, si, so,
            B, J,
            BLOCK_J=BLOCK_J, BLOCK_B=BLOCK_B,
        )
        return out
