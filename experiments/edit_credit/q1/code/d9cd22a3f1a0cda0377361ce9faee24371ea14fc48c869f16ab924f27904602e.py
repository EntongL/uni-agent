import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- cat_dim == 1 : cat(x1,x2,dim=1) then .t().  x1 (B,D1), x2 (B,D2) ----
# out (D1+D2, B): out[r=b, c=m]=x1[m,b] for m<D1 ; out[r=b, c=m]=x2[m,b] for m>=D1.
@triton.jit
def _cd1(x1_ptr, x2_ptr, out_ptr,
         B, D1, D2, S,
         BR: tl.constexpr, BC: tl.constexpr, num_warps: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_r = pid_r * BR + tl.arange(0, BR)
    offs_c = pid_c * BC + tl.arange(0, BC)
    r_ok = offs_r < B
    c_ok = offs_c < D1 + D2
    ok = r_ok[:, None] & c_ok[None, :]
    in1 = r_ok[:, None] & (offs_c[None, :] < D1)
    in2 = r_ok[:, None] & (offs_c[None, :] >= D1)
    a1 = x1_ptr + (offs_c[None, :] - D1) * S + offs_r[:, None]
    a2 = x2_ptr + (offs_c[None, :] - D1) * S + offs_r[:, None]
    optr = out_ptr + offs_r[:, None] * (D1 + D2) + offs_c[None, :]
    v1 = tl.load(a1, mask=in1, other=0.0)
    v2 = tl.load(a2, mask=in2, other=0.0)
    tl.store(optr, v1, mask=in1)
    tl.store(optr, v2, mask=in2)


# ---- cat_dim == 0 : cat(x1,x2,dim=0) then .t().  x1 (R1,C), x2 (R2,C) ----
# out (C, R1+R2): out[c,r]=x1[r,c] for r<R1 ; out[c,r]=x2[r,c] for r>=R1.
@triton.jit
def _cd0(x1_ptr, x2_ptr, out_ptr,
         C, R1, R2, S,
         BC: tl.constexpr, BR: tl.constexpr, num_warps: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    offs_c = pid_c * BC + tl.arange(0, BC)
    offs_r = pid_r * BR + tl.arange(0, BR)
    c_ok = offs_c < C
    r_ok = offs_r < R1 + R2
    ok = c_ok[:, None] & r_ok[None, :]
    in1 = c_ok[:, None] & (offs_r[None, :] < R1)
    in2 = c_ok[:, None] & (offs_r[None, :] >= R1)
    a1 = x1_ptr + (offs_r[None, :] - R1) * S + offs_c[:, None]
    a2 = x2_ptr + (offs_r[None, :] - R1) * S + offs_c[:, None]
    optr = out_ptr + offs_c[:, None] * (R1 + R2) + offs_r[None, :]
    v1 = tl.load(a1, mask=in1, other=0.0)
    v2 = tl.load(a2, mask=in2, other=0.0)
    tl.store(optr, v1, mask=in1)
    tl.store(optr, v2, mask=in2)


def _npow2(x):
    n = 1
    while n < x:
        n <<= 1
    return n


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        cat_dim = self.cat_dim
        dev = x1.device
        if cat_dim == 1:
            B = x1.shape[0]
            D1 = x1.shape[1]
            D2 = x2.shape[1]
            S = B
            R = B
            C = D1 + D2
            out = torch.empty((R, C), device=dev, dtype=x1.dtype)
            C1 = max(1, _npow2(D1))
            C2 = max(1, _npow2(D2))
            bc = C1 if C1 >= C2 else C2
            bc = min(bc, 256)
            br = min(_npow2(B), 128)
            if br < 32 and D1 + D2 <= 1024:
                br = min(_npow2(max(B, 32)), 128)
            if bc > 64:
                br = min(br, 32)
            if bc > 128:
                br = min(br, 16)
            grid = (triton.cdiv(B, br), triton.cdiv(C, bc))
            _cd1[grid](x1, x2, out, B, D1, D2, S, BR=br, BC=bc, num_warps=4)
        elif cat_dim == 0:
            R1 = x1.shape[0]
            R2 = x2.shape[0]
            C = x1.shape[1]
            S = C
            R = R1 + R2
            out = torch.empty((C, R), device=dev, dtype=x1.dtype)
            R1p = max(1, _npow2(R1))
            R2p = max(1, _npow2(R2))
            br = R1p if R1p >= R2p else R2p
            br = min(br, 256)
            bc = min(_npow2(C), 128)
            if bc < 32 and R1 + R2 <= 1024:
                bc = min(_npow2(max(C, 32)), 128)
            if br > 64:
                bc = min(bc, 32)
            if br > 128:
                bc = min(bc, 16)
            grid = (triton.cdiv(C, bc), triton.cdiv(R, br))
            _cd0[grid](x1, x2, out, C, R1, R2, S, BC=bc, BR=br, num_warps=4)
        else:
            out = torch.t(torch.cat((x1, x2), dim=cat_dim))
        return out
