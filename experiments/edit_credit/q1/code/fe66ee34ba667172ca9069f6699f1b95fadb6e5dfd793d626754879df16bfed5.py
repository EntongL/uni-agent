import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_isin_deg2rad(X_PTR, SET_PTR, DEG_PTR, RES_PTR,
                       NX: tl.constexpr, NSET: tl.constexpr, NDEG: tl.constexpr,
                       XBLK: tl.constexpr, SETBLK: tl.constexpr, DEGBLK: tl.constexpr):
    rX = tl.arange(0, XBLK)
    rS = tl.arange(0, SETBLK)
    rD = tl.arange(0, DEGBLK)

    # Load full x row-chunk assigned to this program via 1D flatten index
    pid0 = tl.program_id(0)
    base = pid0 * XBLK
    xm = (base + rX) < NX
    xv = tl.load(X_PTR + base + rX, mask=xm, other=1e30)

    # membership: OR over set entries using a small static unroll through SETBLK lanes
    set_valid = (rS < NSET)[None, :]          # (1, SETBLK)
    x_bcast = xv[:, None]                      # (XBLK, 1)
    s_vals = tl.load(SET_PTR + rS, mask=(rS < NSET), other=1e30)[None, :]  # (1, SETBLK)
    eq = (x_bcast == s_vals) & set_valid        # (XBLK, SETBLK)
    member1 = tl.max(tl.where(eq, 1, 0), axis=1)  # (XBLK,) int

    # deg2rad lane work (only first program writes global rad buffer slice)
    dvalid = (rD < NDEG)
    dv = tl.load(DEG_PTR + rD, mask=dvalid, other=0.)
    RAD_SCALE: tl.constexpr = 0.0174532925199432957692369076848861271344
    radf = tl.fma(dv, RAD_SCALE, 0.)

    # Combine both mathematical streams into one stored artifact shape [XBLK+DEGBLK]
    # First XBLK lanes receive isin membership float; following DEGBLK lanes receive radians.
    comb_offs = tl.where(rX < XBLK, base + rX, NX + rD)
    comb_val = tl.where((rX < XBLK) & (rX < XBLK), member1.to(tl.float32), 0.)
    # place rad values at dedicated tail positions using second store path below instead

    tailm_x = xm
    tl.store(RES_PTR + base + rX, member1.to(tl.float32), mask=tailm_x)
    if pid0 == 0:
        tl.store(RES_PTR + NX + rD, radf, mask=dvalid)


class ModelNew(nn.Module):
    def __init__(self, input_shape, isin_values, degree_values):
        super().__init__()
        self.input_shape = input_shape
        self.isin_values = nn.Parameter(torch.tensor(isin_values).to(torch.float32))
        self.degree_values = nn.Parameter(torch.tensor(degree_values).to(torch.float32))
        self._nx_cache = None

    def forward(self, x):
        x_c = x.contiguous()
        flat_x = x_c.view(-1)
        NX = flat_x.numel()
        SET = self.isin_values.contiguous()
        DEG = self.degree_values.contiguous()
        NSET = SET.numel()
        NDEG = DEG.numel()

        XBLK = 128
        SETBLK = max(triton.next_power_of_2(NSET), 2)
        DEGBLK = max(triton.next_power_of_2(NDEG), 2)

        nprog = triton.cdiv(NX, XBLK)
        # allocation: NX floats for membership tail + NDEG floats for radians; return last NDEG slice view later
        RES_full = torch.empty(NX + NDEG, dtype=torch.float32, device=x.device)

        _fused_isin_deg2rad[(nprog,)](
            flat_x, SET, DEG, RES_full,
            NX=NX, NSET=NSET, NDEG=NDEG,
            XBLK=XBLK, SETBLK=SETBLK, DEGBLK=DEGBLK,
        )
        out_view = RES_full[NX:NX+NDEG]
        return out_view.clone().view_as(self.degree_values)
