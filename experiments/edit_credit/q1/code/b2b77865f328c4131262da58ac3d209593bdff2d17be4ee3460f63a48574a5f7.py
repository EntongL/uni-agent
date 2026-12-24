import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_kernel(
    x_ptr,
    out_ptr,
    C,
    H,
    W,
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

    # one program handles a tile of (b,c) rows; loops over NH output rows
    for work in range(pid, C * NH, step):
        th = work % NH
        bc = work // NH
        c = bc % C
        b = bc // C

        h_out = th
        h_in0 = h_out * Hf

        x_bc = x_ptr + (b * C + c) * H * W
        out_bc = out_ptr + (b * C + c) * NH * NW

        for w_out in range(0, NW):
            w_in0 = w_out * Wf
            wm = offs_w < Wf
            acc = tl.zeros([BW], dtype=tl.float32)
            for h_in in tl.range(h_in0, h_in0 + Hf):
                v = tl.load(x_bc + h_in * W + (w_in0 + offs_w), mask=wm, other=0.0)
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
        NH, NW = self.pool_output_size

        # exact operator semantics: gather along self.gather_dim
        gx = torch.gather(x, self.gather_dim, indices)

        out = torch.empty((B, C, NH, NW), dtype=x.dtype, device=x.device)

        Hf = H // NH
        Wf = W // NW

        NUM_PROGRAMS = 256
        grid = (NUM_PROGRAMS,)
        _adaptive_avgpool2d_kernel[grid](
            gx, out,
            C, H, W, NH, NW,
            Hf=Hf, Wf=Wf,
            NUM_PROGRAMS=NUM_PROGRAMS,
            BW=32,
            num_warps=4,
        )
        return out
