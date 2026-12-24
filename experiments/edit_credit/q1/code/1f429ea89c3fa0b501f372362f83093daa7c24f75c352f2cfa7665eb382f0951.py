import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_avgpool_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    C,
    H,
    W,
    NF,
    NH,
    NW,
    denom,
    Hf: tl.constexpr,
    Wf: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    # out[b,c,th,ww] = (1/denom) * sum_{i in [0,NH)} sum_{j in [0,Wf)}
    #   x[b, c, th*Hf+i, ww*Wf+j + indices[b,c,i, ww*Wf+j]]
    # denom = NH * Wf (the AdaptiveAvgPool2d tile area), computed host-side
    # and passed as a runtime float so no host float() is called on a
    # runtime int kernel argument inside the kernel.
    #
    # indices has shape (B, C, NF, W); NF == NH.  gather_dim == 2 == H.
    #
    # Grid: fixed NUM_PROGRAMS programs; each loops over output cells
    # (th, ww, c, b).  Each cell reduces its (NH, Wf) block with SCALAR
    # loads/stores (no vector tiles, no masks).  The dynamic loop bounds
    # (NH, Wf) are compile-time ints.

    pid = tl.program_id(0)
    step = NUM_PROGRAMS

    num_cells = NW * NH * C

    for work in range(pid, num_cells, step):
        # decompose work -> (b, c, th, ww)
        ww = work % NW
        t = work // NW
        th = t % NH
        bc = t // NH
        c = bc % C
        b = bc // C

        bcc = b * C + c
        xbase = bcc * H * W
        h0 = th * Hf
        w0 = ww * Wf

        acc = tl.zeros([], dtype=tl.float32)
        for i in range(0, NH):
            h = h0 + i
            for j in range(0, Wf):
                col = w0 + j
                g = tl.load(idx_ptr + (bcc * NF + i) * W + col)
                v = tl.load(x_ptr + xbase + h * W + col + g)
                acc += v

        val = (acc / denom).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + (bcc * NH + th) * NW + ww, val)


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
        Hf = H // NH
        Wf = W // NW

        out = torch.empty((B, C, NH, NW), dtype=x.dtype, device=x.device)
        denom = float(NH * Wf)

        NUM_PROGRAMS = 256
        grid = (NUM_PROGRAMS,)
        _gather_avgpool_kernel[grid](
            x, indices, out,
            C, H, W, NF, NH, NW, denom,
            Hf=Hf, Wf=Wf,
            NUM_PROGRAMS=NUM_PROGRAMS,
            num_warps=1,
        )
        return out
