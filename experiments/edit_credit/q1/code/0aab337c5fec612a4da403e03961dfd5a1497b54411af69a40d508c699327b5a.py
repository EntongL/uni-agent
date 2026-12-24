import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_all_kernel(
    x_ptr, out_ptr,
    R, C,
    reduction_dim, repeat_amount,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # Output shape: dim0 = R if reduction_dim==1 else R*repeat_amount
    #              dim1 = C if reduction_dim==0 else C*repeat_amount
    # Each output position reduces over repeat_amount input copies.
    pid = tl.program_id(0)
    num_c_blocks = tl.cdiv((C * repeat_amount) if reduction_dim == 0 else C, BLOCK_C)

    for base_r in range(0, (R * repeat_amount) if reduction_dim == 1 else R, BLOCK_R):
        r_off = base_r + tl.arange(0, BLOCK_R)
        c_off = pid * BLOCK_C + tl.arange(0, BLOCK_C)

        if reduction_dim == 0:
            out_r = r_off
            src_r = r_off // repeat_amount
            oc = c_off
            sc = c_off // repeat_amount
        else:
            oc = c_off
            sc = c_off
            out_r = r_off
            src_r = r_off

        r_mask = (r_off < ((R * repeat_amount) if reduction_dim == 1 else R))
        c_mask = (c_off < ((C * repeat_amount) if reduction_dim == 0 else C))
        mask = r_mask[:, None] & c_mask[None, :]

        acc = tl.full([BLOCK_R, BLOCK_C], 1, tl.int32)
        for k in range(repeat_amount):
            if reduction_dim == 0:
                load_c = sc + k
            else:
                load_c = sc
            load_mask = (r_off < R)[:, None] & (load_c < C)[None, :]
            val = tl.load(x_ptr + src_r[:, None] * C + load_c[None, :],
                           mask=load_mask, other=0)
            acc = acc & (val != 0).to(tl.int32)

        tl.store(out_ptr + out_r[:, None] * ((C * repeat_amount) if reduction_dim == 0 else C) + oc[None, :],
                 acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        rep = self.repeat_interleave_amount
        rd = self.reduction_dim
        out_shape = (R * rep, C) if rd == 0 else (R, C * rep)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_R = 32
        BLOCK_C = 32
        out_c = C * rep if rd == 0 else C
        num_c_blocks = triton.cdiv(out_c, BLOCK_C)
        grid = (num_c_blocks,)

        _repeat_all_kernel[grid](
            x, out, R, C, rd, rep,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
