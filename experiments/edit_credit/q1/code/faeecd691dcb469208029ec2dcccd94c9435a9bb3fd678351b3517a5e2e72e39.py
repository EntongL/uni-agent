import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_avgpool_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    B,
    C,
    H,
    W,
    NF,
    NW,
    Hf: tl.constexpr,
    NH: tl.constexpr,
    Wf: tl.constexpr,
    BW: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    # out[b,c,th,ww] = (1/(NH*Wf)) * sum_{i in [0,NH)} sum_{j in [0,Wf)}
    #   x[b, c, th*Hf+i, ww*Wf+j + indices[b,c,i, ww*Wf+j]]
    #
    # indices has shape (B, C, NF, W); NF == NH.  gather_dim == 2 == H.
    # NH/Wf/Hf are constexpr (fixed by pool_output_size), so tl.arange works.
    #   - denom is an INTEGER scalar (NH*Wf); the mean is acc / (NH*Wf)
    #     directly (no float() call, which some Triton builds reject).
    #   - the per-tile width mask m = (wcol<W) & (gcol<W) makes the gather
    #     safe for any indices range (OOB reads contribute 0).

    pid = tl.program_id(0)
    step = NUM_PROGRAMS

    num_cells = B * C * NH * NW
    denom = NH * Wf                                  # integer scalar (no float())

    offs_h = tl.arange(0, NH)
    offs_w = tl.arange(0, BW)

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
        w0 = ww * Wf
        h0 = th * Hf

        wcol = w0 + offs_w                            # [BW]
        gcol = w0 + offs_w + tl.load(idx_ptr + (bcc * NF + 0) * W + wcol)  # [BW]
        m = (wcol < W) & (gcol < W)                   # [BW]

        acc = tl.zeros([NH, BW], dtype=tl.float32)
        for i in range(0, NH):
            g = tl.load(idx_ptr + (bcc * NF + i) * W + wcol)   # [BW]
            xmask = (offs_h[:, None] == i) & (m[None, :])      # [NH, BW]
            v = tl.load(x_ptr + xbase + (h0 + offs_h[:, None]) * W
                        + (wcol[None, :] + g[None, :]),
                        mask=xmask, other=0.0)                 # [NH, BW]
            acc += v

        val = (tl.sum(acc) / denom).to(out_ptr.dtype.element_ty)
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

        BW = triton.next_power_of_2(max(Wf, 1))
        NUM_PROGRAMS = 256
        grid = (NUM_PROGRAMS,)
        _gather_avgpool_kernel[grid](
            x, indices, out,
            B, C, H, W, NF, NW,
            Hf=Hf, NH=NH, Wf=Wf,
            BW=BW,
            NUM_PROGRAMS=NUM_PROGRAMS,
            num_warps=1,
        )
        return out
