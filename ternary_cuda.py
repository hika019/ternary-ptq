"""Triton kernels for row-major 2-bit ternary weights."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ordered(X, Q, SA, SW, Bias, Y, O, K: tl.constexpr, R: tl.constexpr,
             C: tl.constexpr, A: tl.constexpr, N: tl.constexpr):
    t = tl.program_id(1)
    rows = tl.program_id(0)*32 + tl.arange(0, 32)
    valid = rows < O
    acc = tl.full((32,), 0., tl.float32)
    start = 0
    while start < K:
        end = tl.minimum(K, tl.minimum((start//C+1)*C, (start//A+1)*A))
        dot = tl.full((32,), 0, tl.int64 if K > 16909320 else tl.int32)
        for pos in range(start, end, N):
            k = pos + tl.arange(0, N)
            x = tl.load(X+t*K+k, k < end, 0).to(tl.int32)
            offset = rows[:, None].to(tl.int64)*((K+3)//4) + k[None, :]//4
            byte = tl.load(Q+offset, valid[:, None] & (k[None, :] < end), 0).to(tl.int32)
            q = ((byte >> ((k[None, :] % 4)*2)) & 3) - 1
            dot += tl.sum(q*x[None, :], 1)
        sw = tl.load(SW+(rows//R)*((K+C-1)//C)+start//C, valid, 0).to(tl.float32)
        sa = tl.load(SA+t*((K+A-1)//A)+start//A)
        acc += dot.to(tl.float32)*sw*sa
        start = end
    if Bias is not None:
        acc += tl.load(Bias+rows, valid, 0).to(tl.float32)
    tl.store(Y+t*O+rows, acc, valid)


@triton.jit
def _g4(X, Q, SA, SW, Bias, Y, T, O, G: tl.constexpr, M: tl.constexpr):
    # One output row per program. Reuse its expanded weights across M tokens.
    row = tl.program_id(0)
    t = tl.program_id(1)*M + tl.arange(0, M)
    lane = tl.arange(0, 128)
    acc = tl.full((M, 128), 0., tl.float32)
    for start in range(0, G, 128):
        g = start + lane
        b = tl.load(Q+row*G+g, g < G, 0).to(tl.int32)
        w = tl.full((128,), 0, tl.int32)
        for i in tl.static_range(4):
            w = w | (((((b >> (2*i)) & 3)-1) & 255) << (8*i))
        x = tl.load(X+t[:, None]*G+g[None, :], (t[:, None] < T) & (g[None, :] < G), 0)
        dot = tl.inline_asm_elementwise(
            "dp4a.s32.s32 $0, $1, $2, 0;", constraints="=r,r,r",
            args=[x, tl.broadcast_to(w[None,:], (M,128))], dtype=tl.int32, is_pure=True, pack=1)
        sw = tl.load(SW+row*G+g, g < G, 0).to(tl.float32)
        sa = tl.load(SA+t, t < T, 0)
        acc += dot.to(tl.float32)*sw[None,:]*sa[:,None]
    y = tl.sum(acc, 1)
    if Bias is not None:
        y += tl.load(Bias+row).to(tl.float32)
    tl.store(Y+t*O+row, y, t < T)


def linear(x, q, sa, sw, r, c, a, bias, dtype, ordered=False):
    t, k = x.shape
    o = q.size(0)
    y = torch.empty((t,o), device=x.device, dtype=dtype)
    with torch.cuda.device(x.device):
        if not ordered and r == 1 and c == 4 and a == k and k % 4 == 0:
            m = 1 if t == 1 else 8
            _g4[(o, triton.cdiv(t,m))](x.view(torch.int32), q, sa, sw, bias, y,
                                        t, o, k//4, m, num_warps=1 if m == 1 else 4)
        else:
            n = min(128, triton.next_power_of_2(min(k,c,a)))
            _ordered[(triton.cdiv(o,32), t)](x, q, sa, sw, bias, y, o, k, r, c, a, n,
                                             enable_fp_fusion=False)
    return y
