import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_avgpool2d_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    C,
    H,
    W,
    NF,
    NH,
    NW,
    Hf: tl.constexpr,
    Wf: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    step: tl.constexpr = NUM_PROGRAMS

    inv_denom: tl.constexpr = 1.0 / float(Hf * Wf)
    offs_w = tl.arange(0, BW)
    wm = offs_w < Wf

    # one program handles a tile of (b,c) rows; loops over NH output rows
    for work in range(pid, C * NH, step):
        th = work % NH
        bc = work // NH
        c = bc % C
        b = bc // C

        h_out = th
        h_in0 = h_out * Hf

        x_bc = x_ptr + (b * C + c) * H * W
        # gather base for (b,c,*,*): indices[b, c, i, w_in]
        idx_bc = idx_ptr + (b * C + c) * NF * W
        out_bc = out_ptr + (b * C + c) * NH * NW

        for w_out in range(0, NW):
            w_in0 = w_out * Wf
            wcol = w_in0 + offs_w            # [BW] column positions (constant in i)

            acc = tl.zeros([BW], dtype=tl.float32)
            # i indexes the NF rows of the gathered tensor (dim == gather_dim)
            for i in range(0, NH):
                ii = h_in0 + i
                g = tl.load(idx_bc + i * W + wcol, mask=wm, other=0)  # [BW] per-row gather idx
                idx_off = ii * W + wcol + g        # [BW] broadcast index tensor
                v = tl.load(x_bc + idx_off, mask=wm, other=0.0)       # x[b,c,ii,g[b,c,i,w_in]]
                acc += v

            res = tl.sum(acc) * inv_denom
            tl.store(out_bc + h_out * NW + w_out, res.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        NF = self.num_features
        NH, NW = self.pool_output_size

        out = torch.empty((B, C, NH, NW), dtype=x.dtype, device=x.device)

        Hf = H // NH
        Wf = W // NW

        NUM_PROGRAMS = 256
        grid = (NUM_PROGRAMS,)
        _gather_adaptive_avgpool2d_kernel[grid](
            x, indices, out,
            C, H, W, NF, NH, NW,
            Hf=Hf, Wf=Wf,
            NUM_PROGRAMS=NUM_PROGRAMS,
            BW=32,
            num_warps=4,
        )
        return out
