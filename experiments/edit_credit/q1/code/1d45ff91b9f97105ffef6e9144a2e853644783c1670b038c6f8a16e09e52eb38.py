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
    NHp,
    Wf,
    NUM_PROGRAMS: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    step: tl.constexpr = NUM_PROGRAMS

    # one program handles a tile of (b,c) rows; loops over NH output rows
    for work in range(pid, C * NH, step):
        th = work % NH
        bc = work // NH
        c = bc % C
        b = bc // C

        h_out = th

        # adaptive floor window over source h-rows
        h_in0 = (h_out * H) // NH
        h_in1 = ((h_out + 1) * H) // NH
        denom = float(h_in1 - h_in0)

        # indices row pointer: indices[b, c, h_out, :]  (shape B,C,NF,W)
        idx_row = idx_ptr + (b * C + c) * NF * W + h_out * W
        # x base for (b, c, *, *)
        x_bc = x_ptr + (b * C + c) * H * W

        offs_w = tl.arange(0, BW)

        for w_out in range(0, NW):
            w_in0 = (w_out * W) // NW
            w_in1 = ((w_out + 1) * W) // NW
            n_w = w_in1 - w_in0

            # gather indices for the w_in range
            wm = offs_w < n_w
            g = tl.load(idx_row + w_in0 + offs_w, mask=wm, other=0)

            acc = tl.zeros([BW], dtype=tl.float32)
            for h_in in tl.range(h_in0, h_in1):
                v = tl.load(x_bc + h_in * W + g, mask=wm, other=0.0)
                acc += v

            res = tl.sum(acc) / (denom * float(n_w))
            tl.store(out_ptr + (b * C + c) * NH * NW + h_out * NW + w_out,
                     res.to(out_ptr.dtype.element_ty))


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
        NHp = max(1, Hf + 1)
        Wf = W // NW

        # fixed grid of 256 programs, loop tiles with num_programs(0)
        NUM_PROGRAMS = 256
        grid = (NUM_PROGRAMS,)
        _gather_adaptive_avgpool2d_kernel[grid](
            x, indices, out,
            C, H, W, NF, NH, NW,
            NHp, Wf,
            NUM_PROGRAMS=NUM_PROGRAMS,
            BW=32,
            num_warps=4,
        )
        return out
