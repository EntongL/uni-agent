import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(
    X, O,
    n_out,
    c_dim, d_dim, split_size,
    # input shape
    i0, i1, i2, i3,
    # input strides (elements)
    s_i0, s_i1, s_i2, s_i3,
    # output strides (elements)
    s_o0, s_o1, s_o2, s_o3,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out

    # Output is 4D with shape (o0,o1,o2,o3) == (i0, o1, i2, i3)
    # where o1 = out dim1 size (may differ from i1 when c==d differs).
    # We compute output multi-index from a flat linear index assuming
    # output is contiguous C-order with dims (o0,o1,o2,o3).
    # o0,o2,o3 equal i0,i2,i3. o1 = out1.
    # Pass out1 via n_out relationship: o1 = n_out // (i0*i2*i3).
    o23 = i2 * i3
    o1 = n_out // (i0 * o23)

    # deconstruct flat out index (C order: last dim fastest)
    t = offs
    i3o = t % i3
    t = t // i3
    i2o = t % i2
    t = t // i2
    i1o = t % o1
    i0o = t // o1

    # source index for each output dim j:
    # if j == c_dim and j != d_dim: src_j = i_j % i_j (identity in c when c!=d handled below)
    # General mapping:
    #   in_c = (c==d) ? i_c : (i_c % i_c_in)
    #   in_d = (c==d) ? i_d : ((i_c // i_c_in) * split_size + i_d)
    #   in_j = i_j for j not in {c,d}
    # Here output multi-indices are i0o,i1o,i2o,i3o and in_size per dim = i0..i3.

    # index value and in_size for each output dim
    idx_c = tl.where(c_dim == 0, i0o, tl.where(c_dim == 1, i1o, tl.where(c_dim == 2, i2o, i3o)))
    idx_d = tl.where(d_dim == 0, i0o, tl.where(d_dim == 1, i1o, tl.where(d_dim == 2, i2o, i3o)))
    in_c = tl.where(c_dim == 0, i0, tl.where(c_dim == 1, i1, tl.where(c_dim == 2, i2, i3)))

    same = (c_dim == d_dim)
    in_c_src = tl.where(same, idx_c, idx_c % in_c)
    stack = idx_c // in_c
    in_d_src = tl.where(same, idx_d, stack * split_size + idx_d)

    # per-dim source indices
    j0 = tl.where(c_dim == 0, in_c_src, tl.where(d_dim == 0, in_d_src, i0o))
    j1 = tl.where(c_dim == 1, in_c_src, tl.where(d_dim == 1, in_d_src, i1o))
    j2 = tl.where(c_dim == 2, in_c_src, tl.where(d_dim == 2, in_d_src, i2o))
    j3 = tl.where(c_dim == 3, in_c_src, tl.where(d_dim == 3, in_d_src, i3o))

    src_off = j0 * s_i0 + j1 * s_i1 + j2 * s_i2 + j3 * s_i3
    val = tl.load(X + src_off, mask=mask)
    val = tl.ceil(val)

    out_off = i0o * s_o0 + i1o * s_o1 + i2o * s_o2 + i3o * s_o3
    tl.store(O + out_off, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        split_dim = 1
        split_size = self.split_size_or_sections
        c_dim = self.num_channels

        nd = x.dim()
        in_shape = list(x.shape)
        while len(in_shape) < 4:
            in_shape.append(1)
        in_shape = in_shape[:4]

        if c_dim == split_dim:
            # split then cat along same dim reconstructs original layout -> ceil
            out_shape = list(in_shape)
        else:
            K = in_shape[split_dim] // split_size
            out_shape = list(in_shape)
            out_shape[c_dim] = K * in_shape[c_dim]
            out_shape[split_dim] = split_size

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        o0, o1, o2, o3 = out_shape
        o0, o1, o2, o3 = o0 if nd >= 1 else 1, o1 if nd >= 2 else 1, o2 if nd >= 3 else 1, o3 if nd >= 4 else 1
        # output dims: dim0=i0, dim1=out1, dim2=i2, dim3=i3
        out0 = in_shape[0]
        out1 = out_shape[1]
        out2 = in_shape[2]
        out3 = in_shape[3]
        n_out = out0 * out1 * out2 * out3

        in_strides = x.stride()
        in_strides = [in_strides[i] if i < nd else 1 for i in range(4)]
        out_strides = out.stride()
        out_strides = [out_strides[i] if i < nd else 1 for i in range(4)]

        # For the kernel we pass i0,i1,i2,i3 as the *input* sizes used for
        # deconstruction. The kernel deconstructs using (i0,o1,i2,i3) where
        # o1 = n_out//(i0*i2*i3). We pass in_shape but override dim1 handling:
        # pass i1 = in_shape[1] only valid when c==d; when c!=d dim1 decon uses
        # out1 which the kernel computes. We pass i0,in_shape[1],i2,i3.
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _ceil_split_cat_kernel[grid](
            x, out,
            n_out,
            c_dim, split_dim, split_size,
            in_shape[0], in_shape[1], in_shape[2], in_shape[3],
            in_strides[0], in_strides[1], in_strides[2], in_strides[3],
            out_strides[0], out_strides[1], out_strides[2], out_strides[3],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
