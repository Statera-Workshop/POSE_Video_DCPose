"""
Phase 11 W2 - pose estimation (POSE), S-train from scratch on SYNTHETIC articulated figures (no human images, no licensed motion data).
2D (simplebaseline hourglass hrnet cpn tokenpose transpose hrformer simcc): 13 joints of a random kinematic tree drawn as coloured limbs over a
   textured background with distractor limbs, 128x96 RGB, one centred figure (top-down). value = PCK@0.1 (joint within 10 % of the figure height),
   1,024 fixed test images; pass >= predicting the mean pose + 0.20
3D lifting (martinez videopose3d poseformer mhformer): smooth random 3D joint-angle sequences seen by a pinhole camera; 9 noisy 2D frames ->
   root-relative 3D pose of the centre frame. value = 1 - MPJPE / MPJPE(mean pose); pass >= 0.30
Light re-implementations of the core architecture, no tuning. Loss rule: last-10% <= 0.8 x first-10%.
"""
import argparse
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P

J, H, W = 13, 128, 96            # 0 head 1 neck 2-4 r-arm 5-7 l-arm 8 pelvis is implied; 8-10 r-leg 11-12.. see PAR
PAR = [1, 1, 1, 2, 3, 1, 5, 6, 1, 8, 9, 8, 11]                       # 8 = pelvis, 9-10 right leg, 11-12 left leg
LEN = [.16, 0, .13, .16, .15, .13, .16, .15, .30, .23, .23, .23, .23]
ORD = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
BASE = [-90, 0, 160, 100, 95, 20, 80, 85, 90, 105, 95, 75, 85]; SPR = [20, 0, 15, 70, 70, 15, 70, 70, 10, 35, 35, 35, 35]
PAIR = [(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (8, 11), (11, 12)]


def tree2d(B, g, dev):
    a = (torch.tensor(BASE, device=dev) + (torch.rand(B, J, device=dev, generator=g) * 2 - 1) * torch.tensor(SPR, device=dev)) * math.pi / 180; p = torch.zeros(B, J, 2, device=dev); L = torch.tensor(LEN, device=dev)
    for j in ORD:
        p[:, j] = p[:, PAR[j]] + L[j] * torch.stack([a[:, j].cos(), a[:, j].sin()], 1)
    lo, hi = p.amin(1, keepdim=True), p.amax(1, keepdim=True); s = torch.minimum(W * .8 / (hi - lo)[..., 0], H * .85 / (hi - lo)[..., 1])[..., None] * (torch.rand(B, 1, 1, device=dev, generator=g) * .25 + .75)
    return (p - (lo + hi) / 2) * s + torch.tensor([W / 2, H / 2], device=dev) + (torch.rand(B, 1, 2, device=dev, generator=g) - .5) * 8


def render(p, g):
    B, dev = len(p), p.device; r = lambda *s: torch.rand(*s, device=dev, generator=g); x = F.interpolate(r(B, 3, 16, 12), size=(H, W), mode="bilinear") * .6 + F.interpolate(r(B, 3, 64, 48), size=(H, W)) * .3
    yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij"); q = torch.stack([xx, yy], -1); da = r(B, 6, 2) * torch.tensor([W, H], device=dev); A = torch.cat([da, p[:, [i for i, _ in PAIR]]], 1); C = torch.cat([da + (r(B, 6, 2) - .5) * 50, p[:, [j for _, j in PAIR]]], 1); n = A.shape[1]
    base = r(B, 3, 1); col = torch.cat([r(B, 3, 6), (base + (torch.linspace(-.35, .35, 12, device=dev)[None, None] * (r(B, 3, 1) * .4 + .8))).clamp(0, 1)], 2); wd = torch.cat([r(B, 6) * 3 + 1.5, r(B, 12) * 1.5 + 2.5], 1)
    for k in range(n):
        d = C[:, k] - A[:, k]; v = q[None] - A[:, k, None, None]; t = ((v * d[:, None, None]).sum(-1) / (d ** 2).sum(-1)[:, None, None].clamp(min=1e-3)).clamp(0, 1); e = (v - t[..., None] * d[:, None, None]).norm(dim=-1); m = torch.sigmoid((wd[:, k, None, None] - e) * 2)[:, None]; x = x * (1 - m) + col[:, :, k, None, None] * m
    h = p[:, 0]; m = torch.sigmoid((5 - (q[None] - h[:, None, None]).norm(dim=-1)) * 2)[:, None]; x = x * (1 - m) + col[:, :, 6, None, None] * m; return (x + torch.randn(x.shape, device=dev, generator=g) * .04 - .5) * 2


def cbr(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class Rb(nn.Module):
    def __init__(s, i, o=None, st=1):
        super().__init__(); o = o or i; s.f = nn.Sequential(cbr(i, o, 3, st), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)); s.s = nn.Identity() if i == o and st == 1 else nn.Conv2d(i, o, 1, st)

    def forward(s, x):
        return F.relu(s.s(x) + s.f(x))


def up(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class Heat(nn.Module):                          # heat maps at 1/4 resolution, sigma 1.5, soft decoding with a 3x3 centre of mass
    def tgt(s, p):
        yy, xx = torch.meshgrid(torch.arange(H // 4, device=p.device), torch.arange(W // 4, device=p.device), indexing="ij"); q = (p - 1.5) / 4; return torch.exp(-((xx - q[..., 0, None, None]) ** 2 + (yy - q[..., 1, None, None]) ** 2) / 4.5)

    def loss(s, x, p):
        o = s.maps(x); t = s.tgt(p); return sum(F.mse_loss(h, t) for h in o) * 100

    def forward(s, x):
        h = s.maps(x)[-1]; B = len(h); w = W // 4; i = h.flatten(2).argmax(-1); cx, cy = (i % w).float(), (i // w).float(); yy, xx = torch.meshgrid(torch.arange(H // 4, device=h.device).float(), torch.arange(w, device=h.device).float(), indexing="ij"); m = (((xx - cx[..., None, None]).abs() <= 1) & ((yy - cy[..., None, None]).abs() <= 1)) * h.clamp(min=1e-6); z = m.sum((-1, -2)); return torch.stack([(m * xx).sum((-1, -2)) / z, (m * yy).sum((-1, -2)) / z], -1) * 4 + 1.5


def back(c=32):
    return nn.ModuleList([nn.Sequential(cbr(3, c, 3, 2), Rb(c, c, 2)), Rb(c, 2 * c, 2), Rb(2 * c, 4 * c, 2), Rb(4 * c, 8 * c, 2)])


class SimpleBaseline(Heat):
    def __init__(s, c=32):
        super().__init__(); s.b = back(c); s.u = nn.Sequential(up(8 * c, 128), up(128, 128), up(128, 128), nn.Conv2d(128, J, 1))

    def maps(s, x):
        for b in s.b:
            x = b(x)
        return [s.u(x)]


class HG(nn.Module):
    def __init__(s, n, c):
        super().__init__(); s.a, s.b, s.d = Rb(c), Rb(c), Rb(c); s.m = HG(n - 1, c) if n > 1 else Rb(c)

    def forward(s, x):
        return s.a(x) + F.interpolate(s.d(s.m(s.b(F.max_pool2d(x, 2)))), scale_factor=2)


class Hourglass(Heat):
    def __init__(s, c=64, n=2):
        super().__init__(); s.i = nn.Sequential(cbr(3, c, 3, 2), Rb(c, c, 2)); s.h = nn.ModuleList(nn.Sequential(HG(3, c), Rb(c)) for _ in range(n)); s.o = nn.ModuleList(nn.Conv2d(c, J, 1) for _ in range(n)); s.r = nn.ModuleList(nn.Conv2d(c + J, c, 1) for _ in range(n - 1))

    def maps(s, x):
        x = s.i(x); o = []
        for k, h in enumerate(s.h):
            y = h(x); o.append(s.o[k](y))
            if k < len(s.r):
                x = x + s.r[k](torch.cat([y, o[-1]], 1))
        return o


class WAtt(nn.Module):                          # local-window self attention + depth-wise convolution FFN (HRFormer block)
    def __init__(s, c, w=4):
        super().__init__(); s.w = w; s.n = nn.LayerNorm(c); s.a = nn.MultiheadAttention(c, 4, batch_first=True); s.f = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.BatchNorm2d(2 * c), nn.GELU(), nn.Conv2d(2 * c, 2 * c, 3, 1, 1, groups=2 * c), nn.BatchNorm2d(2 * c), nn.GELU(), nn.Conv2d(2 * c, c, 1), nn.BatchNorm2d(c))

    def forward(s, x):
        B, C, h, w = x.shape; k = s.w if h % s.w == 0 and w % s.w == 0 else 2; y = x.view(B, C, h // k, k, w // k, k).permute(0, 2, 4, 3, 5, 1).reshape(-1, k * k, C); z = s.n(y); y = y + s.a(z, z, z, need_weights=False)[0]; x = y.view(B, h // k, w // k, k, k, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, h, w); return x + s.f(x)


class HRNet(Heat):                              # parallel 1/4, 1/8, 1/16 branches with repeated multi-scale fusion
    def __init__(s, c=32, blk=Rb, R=3, bn=False):   # bn: BatchNorm after every fusion (HRFormer v2)
        super().__init__(); cs = [c, 2 * c, 4 * c]; s.act = F.gelu if bn else F.relu; s.n = nn.ModuleList(nn.ModuleList(nn.BatchNorm2d(k) if bn else nn.Identity() for k in cs) for _ in range(R)); s.i = nn.Sequential(cbr(3, c, 3, 2), Rb(c, c, 2)); s.t = nn.ModuleList([cbr(c, 2 * c, 3, 2), cbr(2 * c, 4 * c, 3, 2)]); s.b = nn.ModuleList(nn.ModuleList(nn.Sequential(blk(k), blk(k)) for k in cs) for _ in range(R)); s.o = nn.Conv2d(c, J, 1)
        s.f = nn.ModuleList(nn.ModuleList(nn.ModuleList(nn.Identity() if i == j else (nn.Conv2d(cs[j], cs[i], 1) if j > i else nn.Sequential(*[cbr(cs[j + k], cs[j + k + 1], 3, 2) for k in range(i - j)])) for j in range(3)) for i in range(3)) for _ in range(R))

    def maps(s, x):
        a = s.i(x); b = s.t[0](a); X = [a, b, s.t[1](b)]
        for r, f, n in zip(s.b, s.f, s.n):
            X = [m(v) for m, v in zip(r, X)]; X = [s.act(n[i](sum(F.interpolate(f[i][j](X[j]), scale_factor=2 ** (j - i)) if j > i else f[i][j](X[j]) for j in range(3)))) for i in range(3)]
        return [s.o(X[0])]


class CPN(Heat):                                # GlobalNet (feature pyramid) + RefineNet, online hard keypoint mining (top 6) on the refined maps
    def __init__(s, c=32, d=64):
        super().__init__(); s.b = back(c); s.l = nn.ModuleList(nn.Conv2d(k * c, d, 1) for k in (1, 2, 4, 8)); s.g = nn.ModuleList(nn.Conv2d(d, J, 3, 1, 1) for _ in range(4)); s.r = nn.ModuleList(nn.Sequential(*[Rb(d) for _ in range(i)]) for i in range(4)); s.o = nn.Sequential(Rb(4 * d, d), nn.Conv2d(d, J, 1))

    def maps(s, x):
        F_ = []
        for b in s.b:
            x = b(x); F_.append(x)
        p = None; Q = []
        for i in (3, 2, 1, 0):
            y = s.l[i](F_[i]); p = y if p is None else y + F.interpolate(p, scale_factor=2); Q.insert(0, p)
        u = lambda v, i: F.interpolate(v, scale_factor=2 ** i, mode="bilinear") if i else v; return [u(s.g[i](Q[i]), i) for i in range(4)] + [s.o(torch.cat([u(s.r[i](Q[i]), i) for i in range(4)], 1))]

    def loss(s, x, p):
        o = s.maps(x); t = s.tgt(p); return (sum(F.mse_loss(h, t) for h in o[:-1]) / 4 + ((o[-1] - t) ** 2).mean((2, 3)).topk(6, 1)[0].mean()) * 100


def enc(c, L):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(c, 4, 2 * c, 0., batch_first=True, norm_first=True, activation="gelu"), L, enable_nested_tensor=False)


class TransPose(Heat):                          # CNN to 1/8, transformer encoder over all positions, deconvolution to 1/4
    def __init__(s, c=32, d=96):
        super().__init__(); s.b = back(c)[:2]; s.i = nn.Conv2d(2 * c, d, 1); s.p = nn.Parameter(torch.randn(1, H * W // 64, d) * .02); s.e = enc(d, 4); s.o = nn.Sequential(up(d, d), nn.Conv2d(d, J, 1))

    def feat(s, x):
        for b in s.b:
            x = b(x)
        return s.i(x)

    def maps(s, x):
        x = s.feat(x); return [s.o(s.e(x.flatten(2).transpose(1, 2) + s.p).transpose(1, 2).reshape(x.shape))]


class TokenPose(TransPose):                     # keypoint tokens join the visual tokens; each token is decoded to a heat map by an MLP
    def __init__(s, c=32, d=96):
        super().__init__(c, d); s.k = nn.Parameter(torch.randn(1, J, d) * .02); s.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, H * W // 16))

    def maps(s, x):
        x = s.feat(x).flatten(2).transpose(1, 2) + s.p; y = s.e(torch.cat([s.k.expand(len(x), -1, -1), x], 1))[:, :J]; return [s.o(y).view(len(x), J, H // 4, W // 4)]


class SimCC(nn.Module):                         # x and y as two classification problems with 2x sub-pixel bins, Gaussian label smoothing
    def __init__(s, c=32):
        super().__init__(); s.b = back(c); s.k = nn.Conv2d(8 * c, J, 1); s.m = nn.Linear(H * W // 1024, 256); s.x, s.y = nn.Linear(256, 2 * W), nn.Linear(256, 2 * H)

    def lg(s, x):
        for b in s.b:
            x = b(x)
        z = s.m(s.k(x).flatten(2)); return s.x(z), s.y(z)

    def loss(s, x, p):
        L = 0
        for l, c in zip(s.lg(x), (p[..., 0], p[..., 1])):
            t = (-(torch.arange(l.shape[-1], device=l.device) - c[..., None] * 2) ** 2 / 32.).softmax(-1); L = L + F.kl_div(l.log_softmax(-1), t, reduction="none").sum(-1).mean()
        return L

    def forward(s, x):
        a, b = s.lg(x); return torch.stack([a.argmax(-1), b.argmax(-1)], -1).float() / 2


# ------------------------------------------------------------------------------------------ 3D lifting
T3 = 9


def seq3d(B, g, dev):
    r = lambda *s: torch.rand(*s, device=dev, generator=g); L = torch.tensor(LEN, device=dev) * 1.7; b = torch.tensor(BASE, device=dev) * math.pi / 180; sp = torch.tensor(SPR, device=dev) * math.pi / 180; t = torch.linspace(-1, 1, T3, device=dev)[None, :, None]
    an = b + sp * (r(B, 1, J) * 2 - 1 + .4 * torch.sin(t * (r(B, 1, J) * 2 + .5) + r(B, 1, J) * 6.28)); el = sp * .8 * (r(B, 1, J) * 2 - 1 + .4 * torch.sin(t * (r(B, 1, J) * 2 + .5) + r(B, 1, J) * 6.28)); d = torch.stack([an.cos() * el.cos(), an.sin() * el.cos(), el.sin()], -1); p = torch.zeros(B, T3, J, 3, device=dev)
    for j in ORD:
        p[:, :, j] = p[:, :, PAR[j]] + L[j] * d[:, :, j]
    y = r(B, 1) * 6.28 + t[..., 0] * (r(B, 1) - .5); c, s = y.cos(), y.sin(); R = torch.stack([torch.stack([c, 0 * c, s], -1), torch.stack([0 * c, 0 * c + 1, 0 * c], -1), torch.stack([-s, 0 * c, c], -1)], -2); p = torch.einsum("btij,btkj->btki", R, p); p = p - p[:, :, 8:9]; z = p + torch.stack([(r(B, 1) - .5) * 2 + .3 * t[..., 0], (r(B, 1) - .5) + 0 * t[..., 0], r(B, 1) * 3 + 4 + 0 * t[..., 0]], -1)[:, :, None]; u = z[..., :2] / z[..., 2:] + torch.randn(B, T3, J, 2, device=dev, generator=g) * .004; return u, p[:, T3 // 2]


class Lift(nn.Module):
    def nrm(s, u):                              # root-centred 2D + root position
        return torch.cat([(u - u[:, :, 8:9]) * 4, u[:, :, 8:9].expand_as(u)], -1)

    def loss(s, u, y):
        return (s(u) - y).norm(dim=-1).mean()


class Martinez(Lift):                           # single-frame residual MLP
    def __init__(s, c=512):
        super().__init__(); f = lambda: nn.Sequential(nn.Linear(c, c), nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(.1), nn.Linear(c, c), nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(.1)); s.i = nn.Sequential(nn.Linear(J * 4, c), nn.BatchNorm1d(c), nn.ReLU()); s.a, s.b, s.o = f(), f(), nn.Linear(c, J * 3)

    def forward(s, u):
        x = s.i(s.nrm(u)[:, T3 // 2].flatten(1)); x = x + s.a(x); x = x + s.b(x); return s.o(x).view(-1, J, 3)


class VideoPose3D(Lift):                        # dilated temporal convolutions 3 x 3 with residual slices
    def __init__(s, c=512):
        super().__init__(); n = lambda *a, **k: nn.Sequential(nn.Conv1d(*a, bias=False, **k), nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(.1)); s.i, s.a, s.b, s.o = n(J * 4, c, 3), n(c, c, 3, dilation=3), n(c, c, 1), nn.Conv1d(c, J * 3, 1)

    def forward(s, u):
        x = s.i(s.nrm(u).flatten(2).transpose(1, 2)); x = x[:, :, 3:-3] + s.b(s.a(x)); return s.o(x)[:, :, 0].view(-1, J, 3)


class PoseFormer(Lift):                         # spatial transformer over joints, temporal transformer over frames, weighted mean of frames
    def __init__(s, c=32, d=256):
        super().__init__(); s.i = nn.Linear(4, c); s.ps, s.pt = nn.Parameter(torch.randn(J, c) * .02), nn.Parameter(torch.randn(T3, J * c) * .02); s.s = enc(c, 3); s.t = enc(J * c, 3); s.w = nn.Conv1d(T3, 1, 1); s.o = nn.Sequential(nn.LayerNorm(J * c), nn.Linear(J * c, J * 3))

    def forward(s, u):
        B = len(u); x = s.s((s.i(s.nrm(u)) + s.ps).flatten(0, 1)).reshape(B, T3, -1); return s.o(s.w(s.t(x + s.pt))[:, 0]).view(-1, J, 3)


class MHFormer(Lift):                           # three hypotheses: generation (cascaded encoders), self refinement, cross-hypothesis interaction
    def __init__(s, c=128):
        super().__init__(); s.i = nn.ModuleList(nn.Linear(J * 4, c) for _ in range(3)); s.g = nn.ModuleList(enc(c, 1) for _ in range(3)); s.p = nn.Parameter(torch.randn(3, T3, c) * .02); s.r = nn.ModuleList(enc(c, 1) for _ in range(3)); s.x = nn.ModuleList(nn.MultiheadAttention(c, 4, batch_first=True) for _ in range(3)); s.o = nn.Sequential(nn.LayerNorm(3 * c), nn.Linear(3 * c, J * 3))

    def forward(s, u):
        v = s.nrm(u).flatten(2); h, p = [], 0
        for i, g, q in zip(s.i, s.g, s.p):
            p = g(i(v) + q + p); h.append(p)
        h = [r(a) for r, a in zip(s.r, h)]; k = [h[i] + s.x[i](h[(i + 1) % 3], h[(i + 2) % 3], h[i], need_weights=False)[0] for i in range(3)]; return s.o(torch.cat(k, -1).mean(1)).view(-1, J, 3)


M2 = {"simplebaseline": SimpleBaseline, "hourglass": Hourglass, "hrnet": lambda: HRNet(bn=True), "cpn": CPN, "tokenpose": TokenPose, "transpose": TransPose, "hrformer": lambda: HRNet(32, WAtt, bn=True), "simcc": SimCC}
M3 = {"martinez": Martinez, "videopose3d": VideoPose3D, "poseformer": PoseFormer, "mhformer": MHFormer}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=[*M2, *M3]); ap.add_argument("--name", required=True); ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--bs", type=int, default=0); ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--ntest", type=int, default=1024); a = ap.parse_args(); d3 = a.model in M3

    def body(job):
        torch.manual_seed(P.SEED); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); g = torch.Generator(dev).manual_seed(P.SEED); gt = torch.Generator(dev).manual_seed(12345); bs = a.bs or (256 if d3 else 32); n = 8192 if d3 and a.ntest == 1024 else a.ntest; net = (M3 if d3 else M2)[a.model]().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); t0 = time.time(); st = 0

        def data(B, g):
            if d3:
                return seq3d(B, g, dev)
            p = tree2d(B, g, dev); return render(p, g), p
        test = [data(64, gt) for _ in range(n // 64)]; job.extra(params=sum(p.numel() for p in net.parameters()), data="synthetic articulated figures", light_reimplementation=True, seed=P.SEED, bs=bs)
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            l = net.loss(*data(bs, g)); opt.zero_grad(set_to_none=True); l.backward(); q = nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if not torch.isfinite(q):
                job.finish(None, "fail", "non_finite_gradient"); return
            opt.step(); sch.step(); job.log_step(st, 0, l.item()); st += 1
            if st % 1000 == 0:
                print(st, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval()
        with torch.no_grad():
            pr = torch.cat([net(x) for x, _ in test]); y = torch.cat([v for _, v in test]); mean = torch.cat([data(256, g)[1] for _ in range(8)]).mean(0, keepdim=True); torch.save(net.state_dict(), job.dir / "model.pth"); job.extra(train_min=round((time.time() - t0) / 60, 1))
            if d3:
                e, r = (pr - y).norm(dim=-1).mean().item(), (mean - y).norm(dim=-1).mean().item(); job.extra(mpjpe_m=e, mpjpe_mean_pose_m=r); job.finish(1 - e / r)
            else:
                s = (y[..., 1].amax(1) - y[..., 1].amin(1))[:, None]; pck = lambda q, t: ((q - y).norm(dim=-1) < t * s).float().mean().item(); r = pck(mean, .1); job.res["criteria"]["metric_min"] = round(r + .2, 4); job.res["baseline"] = r; job.extra(pck_005=pck(pr, .05), mean_pose_pck=r); job.finish(pck(pr, .1))
    P.run_guarded(lambda: P.Job(a.name, "POSE", "S-train", "MPJPE_skill" if d3 else "PCK_0.1", baseline=0., criteria={"loss_drop": .8, "metric_min": .3}), body)
