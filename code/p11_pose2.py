"""
Phase 11 W5 - pose estimation, part 2 (POSE), S-train from scratch on SYNTHETIC data only (no human images, no licensed data).
multi-person 2D   openpose higherhrnet dekr petr edpose alphapose    128x192 RGB, 1-3 articulated figures.  value = joint F1 (10 % of the figure height,
                  figures matched one to one, extra figures count as errors), 512 fixed images; pass >= mean pose put on the TRUE centre and height + 0.10
video 2D          dcpose      3 frames, the middle one partly occluded. value = PCK@0.1; pass >= mean pose + 0.20
hand              handpointnet (visible surface points) handrgb (96x96 RGB)   21 joints. value = 1 - MPJPE / MPJPE(mean pose); pass >= 0.30
object 6D         gdrnet (one known object, RGB)  value = share with ADD < 0.1 diameter;  nocs (unseen instances of one category, RGB-D)
                  value = share within 10 deg and 0.1 diameter; pass >= best constant pose + 0.20
Light re-implementations of the core idea, no tuning. Loss rule: last-10% <= 0.8 x first-10%.
"""
import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment as hung
import p2common as P
import p11_pose as Q
from p11_pose import J, PAIR, Rb, back, cbr, enc, up

H, W, K = 128, 192, 3


def rnd(g, dev):
    return lambda *s: torch.rand(*s, device=dev, generator=g)


def strokes(x, A, C, wd, col):                  # capsules drawn in order; x B,3,h,w  A,C B,n,2  wd B,n  col B,n,3
    h, w = x.shape[-2:]; yy, xx = torch.meshgrid(torch.arange(h, device=x.device).float(), torch.arange(w, device=x.device).float(), indexing="ij"); q = torch.stack([xx, yy], -1)
    for k in range(A.shape[1]):
        d = C[:, k] - A[:, k]; v = q[None] - A[:, k, None, None]; t = ((v * d[:, None, None]).sum(-1) / (d ** 2).sum(-1)[:, None, None].clamp(min=1e-3)).clamp(0, 1); m = torch.sigmoid((wd[:, k, None, None] - (v - t[..., None] * d[:, None, None]).norm(dim=-1)) * 2)[:, None]; x = x * (1 - m) + col[:, k, :, None, None] * m
    return x


def bg(B, h, w, r):
    return F.interpolate(r(B, 3, h // 8, w // 8), size=(h, w), mode="bilinear") * .6 + F.interpolate(r(B, 3, h // 2, w // 2), size=(h, w)) * .3


# ---------------------------------------------------------------- multi-person scenes
def scene(B, g, dev):                           # x, p B,K,J,2, valid B,K
    r = rnd(g, dev); p = Q.tree2d(B * K, g, dev).view(B, K, J, 2); c = (p.amin(2, keepdim=True) + p.amax(2, keepdim=True)) / 2; o = torch.stack([32 + 64. * torch.arange(K, device=dev).expand(B, -1) + (r(B, K) - .5) * 36, 64 + (r(B, K) - .5) * 28], -1)[:, :, None]
    p = (p - c) * (r(B, K, 1, 1) * .22 + .5) + o; v = r(B, K) < .7; v[torch.arange(B, device=dev), (r(B) * K).long()] = True
    a, b = [i for i, _ in PAIR], [j for _, j in PAIR]; da = r(B, 6, 2) * torch.tensor([W, H], device=dev); base = r(B, K, 1, 3); lc = (base + torch.linspace(-.35, .35, 12, device=dev)[None, None, :, None] * (r(B, K, 1, 3) * .4 + .8)).clamp(0, 1); far = (~v)[..., None, None] * 999.; pp = p + far
    A = torch.cat([da, torch.cat([pp[:, :, a], pp[:, :, :1]], 2).flatten(1, 2)], 1); C = torch.cat([da + (r(B, 6, 2) - .5) * 40, torch.cat([pp[:, :, b], pp[:, :, :1]], 2).flatten(1, 2)], 1)
    wd = torch.cat([r(B, 6) * 2 + 1, torch.cat([r(B, K, 12) + 1.6, torch.full((B, K, 1), 3.2, device=dev)], 2).flatten(1)], 1); col = torch.cat([r(B, 6, 3), torch.cat([lc, lc[:, :, :1]], 2).flatten(1, 2)], 1)
    x = strokes(bg(B, H, W, r), A, C, wd, col); return (x + torch.randn(x.shape, device=dev, generator=g) * .03 - .5) * 2, p, v


def gauss(p, v, s, sg=1.5):                     # p B,K,N,2 -> heat B,N,H/s,W/s (max over people)
    h, w = H // s, W // s; yy, xx = torch.meshgrid(torch.arange(h, device=p.device), torch.arange(w, device=p.device), indexing="ij"); q = (p - (s - 1) / 2) / s; e = torch.exp(-((xx - q[..., 0, None, None]) ** 2 + (yy - q[..., 1, None, None]) ** 2) / (2 * sg ** 2)); return (e * v[:, :, None, None, None]).amax(1)


def peaks(h, n=6, th=.25):                      # h N,hh,ww -> list of (xy in cells with a quarter-cell shift, score) per channel
    N, hh, ww = h.shape; m = h * (h == F.max_pool2d(h[None], 3, 1, 1)[0]); s, i = m.flatten(1).topk(n, 1); g = F.pad(h[None], (1, 1, 1, 1), mode="replicate")[0]; y, x = i // ww, i % ww; c = torch.arange(N, device=h.device)[:, None]; dx = (g[c, y + 1, x + 2] - g[c, y + 1, x]).sign() * .25; dy = (g[c, y + 2, x + 1] - g[c, y, x + 1]).sign() * .25; xy = torch.stack([x + dx, y + dy], -1).cpu().numpy(); s = s.cpu().numpy(); return [(xy[k][s[k] > th], s[k][s[k] > th]) for k in range(N)]


def f1(pred, p, v):                             # pred: list of arrays n,J,2 (nan = joint missing)
    tp = n = 0
    for q, y, m in zip(pred, p.cpu().numpy(), v.cpu().numpy()):
        y = y[m]; n += J * (len(q) + len(y))
        if len(q):
            d = np.linalg.norm(np.asarray(q)[:, None] - y[None], axis=-1); d = np.where(np.isnan(d), 1e3, d); ok = d < .1 * (y[..., 1].max(1) - y[..., 1].min(1))[None, :, None]; s = ok.sum(-1); i, j = hung(-s); tp += s[i, j].sum()
    return 2 * tp / max(1, n)


class Multi(nn.Module):
    metric, bs, test = "joint_F1", 16, 512

    def data(s, B, g, dev):
        return scene(B, g, dev)

    def evaluate(s, T, g, dev):
        pr, P_, V = [], [], []
        for x, p, v in T:
            pr += s.decode(x); P_.append(p); V.append(v)
        p, v = torch.cat(P_), torch.cat(V); q = scene(512, g, dev); f = lambda z: ((z.amin(-2, keepdim=True) + z.amax(-2, keepdim=True)) / 2, (z[..., 1].amax(-1) - z[..., 1].amin(-1))[..., None, None]); c, h = f(q[1]); mean = ((q[1] - c) / h).mean((0, 1)); c, h = f(p); m = (c + h * mean).cpu().numpy(); r = f1([a[b] for a, b in zip(m, v.cpu().numpy())], p, v); return f1(pr, p, v), r, r + .1


class Fpn(nn.Module):                           # 1/4 features
    def __init__(s, d=64, c=32):
        super().__init__(); s.b = back(c); s.l = nn.ModuleList(nn.Conv2d(k * c, d, 1) for k in (1, 2, 4, 8)); s.o = nn.ModuleList(cbr(d, d) for _ in range(4))

    def forward(s, x, lv=0):
        f = []
        for b in s.b:
            x = b(x); f.append(x)
        p = None
        for i in range(3, lv - 1, -1):
            y = s.l[i](f[i]); p = s.o[i](y if p is None else y + F.interpolate(p, scale_factor=2))
        return p


class OpenPose(Multi):                          # stage 1-2: part affinity fields, stage 3-4: heat maps; greedy assembly along the limbs
    def __init__(s, d=64):
        super().__init__(); s.f = Fpn(d); n = lambda i, o: nn.Sequential(cbr(i, d), Rb(d), Rb(d), nn.Conv2d(d, o, 1)); s.s = nn.ModuleList([n(d, 24), n(d + 24, 24), n(d + 24, J), n(d + 24 + J, J)])

    def maps(s, x):
        f = s.f(x); a = s.s[0](f); b = s.s[1](torch.cat([f, a], 1)); c = s.s[2](torch.cat([f, b], 1)); return a, b, c, s.s[3](torch.cat([f, b, c], 1))

    def loss(s, x, p, v):
        a, b, c, e = s.maps(x); t = gauss(p, v, 4); q = (p - 1.5) / 4; yy, xx = torch.meshgrid(torch.arange(H // 4, device=x.device).float(), torch.arange(W // 4, device=x.device).float(), indexing="ij"); z = torch.stack([xx, yy], -1); A, C = q[:, :, [i for i, _ in PAIR]], q[:, :, [j for _, j in PAIR]]; u = C - A; L = u.norm(dim=-1, keepdim=True).clamp(min=1e-3); u = u / L
        w = z[None, None, None] - A[:, :, :, None, None]; al = (w * u[..., None, None, :]).sum(-1); pe = (w[..., 0] * u[..., 1, None, None] - w[..., 1] * u[..., 0, None, None]).abs(); m = ((al > -.5) & (al < L[..., 0, None, None] + .5) & (pe < 1.) & v[:, :, None, None, None]).float(); n = m.sum(1).clamp(min=1); T = torch.stack([(m * u[..., k, None, None]).sum(1) / n for k in (0, 1)], 2).flatten(1, 2); wt = 1 + 4 * (T.abs() > 0).float(); return 100 * (F.mse_loss(c, t) + F.mse_loss(e, t)) + 10 * ((wt * (a - T) ** 2).mean() + (wt * (b - T) ** 2).mean())

    def decode(s, x):
        _, b, _, h = s.maps(x); out = []
        for B_, H_ in zip(b, h):
            pk = [q[0] for q in peaks(H_)]; f = B_.cpu().numpy(); ps = [{1: k} for k in range(len(pk[1]))]
            for l, (i, j) in enumerate(PAIR):
                c = []
                for n, o in enumerate(ps):
                    if i in o:
                        for m in range(len(pk[j])):
                            a, z = pk[i][o[i]], pk[j][m]; d = z - a; u = d / max(1e-3, np.linalg.norm(d)); t = np.linspace(0, 1, 10)[:, None]; q = np.rint(a + t * d).astype(int); q[:, 0] = q[:, 0].clip(0, W // 4 - 1); q[:, 1] = q[:, 1].clip(0, H // 4 - 1); e = f[2 * l, q[:, 1], q[:, 0]] * u[0] + f[2 * l + 1, q[:, 1], q[:, 0]] * u[1]; c.append((e.mean(), n, m))
                un, um = set(), set()
                for e, n, m in sorted(c, reverse=True):
                    if e > .15 and n not in un and m not in um:
                        ps[n][j] = m; un.add(n); um.add(m)
            r = np.full((len(ps), J, 2), np.nan)
            for n, o in enumerate(ps):
                for k, m in o.items():
                    r[n, k] = pk[k][m] * 4 + 1.5
            out.append(r[[len(o) >= 4 for o in ps]])
        return out


class HigherHRNet(Multi):                       # high-resolution backbone, heat maps at 1/4 and (deconvolution) 1/2, associative-embedding tags
    def __init__(s, c=32):
        super().__init__(); s.f = Q.HRNet(c, bn=True); s.f.o = nn.Identity(); s.o = nn.Conv2d(c, 2 * J, 1); s.u = nn.Sequential(up(c + 2 * J, c), Rb(c), Rb(c), nn.Conv2d(c, J, 1))

    def maps(s, x):
        f = s.f.maps(x)[0]; a = s.o(f); return a[:, :J], a[:, J:], s.u(torch.cat([f, a], 1))

    def loss(s, x, p, v):
        h, t, u = s.maps(x); g = ((p + .5) * 2 / torch.tensor([W, H], device=x.device) - 1).transpose(1, 2).flatten(0, 1)[:, None]; e = F.grid_sample(t.flatten(0, 1)[:, None], g, align_corners=False)[:, 0, 0].view(len(x), J, K).transpose(1, 2); m = e.mean(2); pull = ((e - m[..., None]) ** 2).mean(2)[v].mean(); vv = (v[:, None] & v[:, :, None]) & ~torch.eye(K, dtype=torch.bool, device=x.device); d = torch.exp(-((m[:, None] - m[:, :, None]) ** 2) / 2); push = (d * vv).sum() / vv.sum().clamp(min=1); return 100 * (F.mse_loss(h, gauss(p, v, 4)) + F.mse_loss(u, gauss(p, v, 2, 2.))) + .5 * (pull + push)

    def decode(s, x):
        h, t, u = s.maps(x); u = (u + F.interpolate(h, scale_factor=2, mode="bilinear")) / 2; t = F.interpolate(t, scale_factor=2, mode="bilinear").cpu().numpy(); out = []
        for h_, t_ in zip(u, t):
            pk = peaks(h_); gr = []
            for k in [1, 0, 8, 2, 5, 9, 11, 3, 6, 10, 12, 4, 7]:
                xy = pk[k][0]; tg = [t_[k, int(np.clip(round(b), 0, H // 2 - 1)), int(np.clip(round(a), 0, W // 2 - 1))] for a, b in xy]; left = set(range(len(xy)))
                if gr and len(xy):
                    D = np.abs(np.array([np.mean(q["t"]) for q in gr])[:, None] - np.array(tg)[None]); i, j = hung(np.round(D * 2) * 10 - pk[k][1][None])
                    for a, b in zip(i, j):
                        if D[a, b] < 1:
                            gr[a]["t"].append(tg[b]); gr[a]["p"][k] = xy[b]; left.discard(b)
                for b in left:
                    gr.append({"t": [tg[b]], "p": {k: xy[b]}})
            gr = [q for q in gr if len(q["p"]) >= 4]; r = np.full((len(gr), J, 2), np.nan)
            for n, q in enumerate(gr):
                for k, z in q["p"].items():
                    r[n, k] = z * 2 + .5
            out.append(r)
        return out


class DEKR(Multi):                              # centre heat map + 13 separate regression branches, each with its own adaptive (deformable) convolution
    def __init__(s, d=64, c=16):
        super().__init__(); s.f = Fpn(d); s.h = nn.Sequential(Rb(d), nn.Conv2d(d, 1, 1)); s.t = nn.Conv2d(d, J * c, 1); s.of = nn.Conv2d(J * c, J * 18, 3, 1, 1, groups=J); s.w = nn.Conv2d(J * c * 9, J * c, 1, groups=J); s.o = nn.Sequential(nn.BatchNorm2d(J * c), nn.ReLU(), nn.Conv2d(J * c, J * 2, 1, groups=J)); nn.init.normal_(s.of.weight, std=1e-3); s.c = c

    def maps(s, x):
        f = s.f(x); z = s.t(f); B, _, h, w = z.shape; o = s.of(z).view(B * J, 9, 2, h, w).permute(0, 1, 3, 4, 2); yy, xx = torch.meshgrid(torch.arange(h, device=x.device).float(), torch.arange(w, device=x.device).float(), indexing="ij"); k = torch.tensor([[i, j] for j in (-1., 0, 1) for i in (-1., 0, 1)], device=x.device); q = torch.stack([xx, yy], -1) + k[None, :, None, None] + o * 4; q = (q + .5) * 2 / torch.tensor([w, h], device=x.device) - 1
        y = F.grid_sample(z.view(B * J, s.c, h, w), q.reshape(B * J, 9 * h, w, 2), align_corners=False).view(B * J, s.c, 9, h, w).flatten(1, 2).view(B, -1, h, w); return s.h(f), s.o(s.w(y)).view(B, J, 2, h, w)

    def loss(s, x, p, v):
        h, o = s.maps(x); c = (p.amin(2) + p.amax(2)) / 2; t = gauss(c[:, :, None], v, 4, 2.); yy, xx = torch.meshgrid(torch.arange(H // 4, device=x.device), torch.arange(W // 4, device=x.device), indexing="ij"); z = torch.stack([xx, yy], -1) * 4 + 1.5; d = (z[None, None] - c[:, :, None, None]).norm(dim=-1) + (~v)[..., None, None] * 1e3; dm, i = d.min(1); T = p.gather(1, i.flatten(1)[..., None, None].expand(-1, -1, J, 2)).view(len(x), H // 4, W // 4, J, 2) - z[:, :, None]; m = (dm < 8).float(); l = F.smooth_l1_loss(o.permute(0, 3, 4, 1, 2), T / 16, reduction="none", beta=.1).mean((-1, -2)); return 100 * F.mse_loss(h, t) + 5 * (l * m).sum() / m.sum()

    def decode(s, x):
        h, o = s.maps(x); out = []
        for h_, o_ in zip(h, o.cpu().numpy()):
            q, _ = peaks(F.avg_pool2d(h_[None], 3, 1, 1)[0], 5, .3)[0]; r = [np.rint(a).astype(int) * 4 + 1.5 + o_[:, :, min(H // 4 - 1, max(0, int(round(a[1])))), min(W // 4 - 1, max(0, int(round(a[0]))))] * 16 for a in q]; k = []
            for a in r:
                if all(np.linalg.norm(a - b, axis=-1).mean() > 6 for b in k):
                    k.append(a)
            out.append(np.array(k).reshape(-1, J, 2))
        return out


def focal(l, t, a=.25):
    p = l.sigmoid(); return (F.binary_cross_entropy_with_logits(l, t, reduction="none") * (p - t).abs() ** 2 * (a * t + (1 - a) * (1 - t))).sum()


class PETR(Multi):                              # pose proposals from encoder tokens -> person queries refine whole poses -> joint decoder refines each joint
    N = 10

    def __init__(s, d=128):
        super().__init__(); s.f = Fpn(d); s.e = enc(d, 2); s.pe = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d)); D = lambda: nn.TransformerDecoderLayer(d, 4, 2 * d, 0., batch_first=True, norm_first=True, activation="gelu"); s.c0, s.r0 = nn.Linear(d, 1), nn.Linear(d, s.nr()); s.dl = nn.ModuleList(D() for _ in range(2)); s.c1 = nn.ModuleList(nn.Linear(d, 1) for _ in range(2)); s.r1 = nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, s.nr())) for _ in range(2)); s.jq = nn.Parameter(torch.randn(J, d) * .02); s.jl = nn.ModuleList(D() for _ in range(2)); s.jr = nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2)) for _ in range(2))
        for c in [s.c0, *s.c1]:
            nn.init.constant_(c.bias, -4.)
        for r in [*[q[2] for q in s.r1], *[q[2] for q in s.jr]]:
            nn.init.zeros_(r.weight); nn.init.zeros_(r.bias)

    def nr(s):
        return 2 * J

    def refq(s, r):                             # reference position of a person query
        return r.view(*r.shape[:2], J, 2).mean(2)

    def init_pose(s, r, q):
        return r.view(*r.shape[:2], J, 2), []

    def first(s, o, z):                         # token output + token position -> pose in units of 64 px
        return (o.view(*o.shape[:2], J, 2) + z[None, :, None] * 1.).flatten(2)

    def run(s, x):
        f = s.f(x, 1); h, w = f.shape[-2:]; yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"); z = (torch.stack([xx, yy], -1).view(-1, 2) * 8 + 3.5) / 64; m = s.e(f.flatten(2).transpose(1, 2) + s.pe(z)); c = s.c0(m)[..., 0]; r = s.first(s.r0(m), z); O = [(c, r)]; i = c.topk(s.N, 1)[1]; q = m.gather(1, i[..., None].expand(-1, -1, m.shape[-1])); r = r.gather(1, i[..., None].expand(-1, -1, r.shape[-1])).detach(); mp = m + s.pe(z)
        for l, a, b in zip(s.dl, s.c1, s.r1):
            q = l(q + s.pe(s.refq(r)), mp); r = r.detach() + b(q); O.append((a(q)[..., 0], r))
        y, Y = s.init_pose(r, q); B, N = q.shape[:2]; k = (q[:, :, None] + s.jq).flatten(0, 1); y = y.detach(); fm = m.transpose(1, 2).reshape(B, -1, h, w)
        for l, b in zip(s.jl, s.jr):
            g = (y * 64 + .5) * 2 / torch.tensor([W, H], device=x.device) - 1; e = F.grid_sample(fm, g, align_corners=False, padding_mode="border").permute(0, 2, 3, 1).flatten(0, 1); k = l(k + e + s.pe(y).flatten(0, 1), mp[:, None].expand(-1, N, -1, -1).flatten(0, 1)); y = y.detach() + b(k).view(B, N, J, 2); Y.append(y)
        return O, Y

    def tgt(s, p):
        return p.flatten(2) / 64

    def loss(s, x, p, v):
        O, Y = s.run(x); T = s.tgt(p); n = v.sum().clamp(min=1); L = 0
        for c, r in O:
            with torch.no_grad():
                C = (torch.cdist(r.float(), T, p=1) / T.shape[-1] * 5 - 2 * c.sigmoid()[..., None]).cpu().numpy(); I = [hung(C[b][:, v[b].cpu().numpy()]) for b in range(len(x))]
            t = torch.zeros_like(c); ib = torch.cat([torch.full((len(i),), b) for b, (i, _) in enumerate(I)]).to(x.device); iq = torch.from_numpy(np.concatenate([i for i, _ in I])).to(x.device); ig = torch.cat([v[b].nonzero()[:, 0][torch.from_numpy(j).to(x.device)] for b, (_, j) in enumerate(I)]); t[ib, iq] = 1.; L = L + 2 * focal(c, t) / n + 5 * (r[ib, iq] - T[ib, ig]).abs().mean()
        for y in Y:
            L = L + 5 * (y[ib, iq] - p[ib, ig] / 64).abs().mean()
        return L

    def decode(s, x):
        O, Y = s.run(x); c, y = O[-1][0].sigmoid().cpu().numpy(), (Y[-1] * 64).cpu().numpy(); out = []
        for a, b in zip(c, y):
            k = []
            for i in np.argsort(-a):
                if a[i] > .4 and all(np.linalg.norm(b[i] - q, axis=-1).mean() > 6 for q in k):
                    k.append(b[i])
            out.append(np.array(k).reshape(-1, J, 2))
        return out


class EDPose(PETR):                             # explicit box detection first (human decoder), then joints decoded as local queries inside each box
    def __init__(s, d=128):
        super().__init__(d); s.k0 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * J))

    def nr(s):
        return 4                                # cx cy w h

    def refq(s, r):
        return r[..., :2]

    def first(s, o, z):
        return torch.cat([o[..., :2] + z, o[..., 2:]], -1)

    def init_pose(s, r, q):                     # joint queries start at places predicted by the person query, relative to its box
        r = r.detach(); y = r[:, :, None, :2] + r[:, :, None, 2:] * s.k0(q).view(*q.shape[:2], J, 2); return y, [y]

    def tgt(s, p):
        a, b = p.amin(2), p.amax(2); return torch.cat([(a + b) / 2, b - a], -1) / 64


class AlphaPose(Multi):                         # person detector -> crop -> single-person network with symmetric integral regression -> pose NMS
    CH, CW = 96, 72

    def __init__(s, d=64):
        super().__init__(); s.f = Fpn(d); s.h, s.w = nn.Sequential(Rb(d), nn.Conv2d(d, 1, 1)), nn.Sequential(Rb(d), nn.Conv2d(d, 4, 1)); s.b = back(32); s.u = nn.Sequential(up(256, 128), up(128, 96), up(96, 96), nn.Conv2d(96, J, 1))

    def crop(s, x, i, c, z):                    # image index, centre n,2, half height
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, s.CH, device=x.device), torch.linspace(-1, 1, s.CW, device=x.device), indexing="ij"); q = c[:, None, None] + torch.stack([xx * s.CW / s.CH, yy], -1) * z[:, None, None, None]; return F.grid_sample(x[i], (q + .5) * 2 / torch.tensor([W, H], device=x.device) - 1, align_corners=False)

    def sppe(s, y):                             # -> joints in crop units (-1..1 of the half height), heat maps
        for b in s.b:
            y = b(y)
        h = s.u(y); q = h.flatten(2).softmax(-1).view_as(h); a, b = torch.linspace(-1, 1, h.shape[-1], device=y.device) * s.CW / s.CH, torch.linspace(-1, 1, h.shape[-2], device=y.device); return torch.stack([(q.sum(2) * a).sum(-1), (q.sum(3) * b).sum(-1)], -1), h

    def loss(s, x, p, v):
        f = s.f(x); a, b = p.amin(2), p.amax(2); c = (a + b) / 2; t = gauss(c[:, :, None], v, 4, 2.); i, k = v.nonzero(as_tuple=True); C = c[i, k]; q = (C / 4 - .375); w = s.w(f); g = (C + .5) * 2 / torch.tensor([W, H], device=x.device) - 1
        ix = q.round().long(); ix = torch.stack([ix[:, 0].clamp(0, W // 4 - 1), ix[:, 1].clamp(0, H // 4 - 1)], 1); o = w[i, :, ix[:, 1], ix[:, 0]]; T = torch.cat([(C - (ix * 4 + 1.5)) / 4, (b - a)[i, k] / 64], 1); det = 100 * F.mse_loss(s.h(f), t) + F.l1_loss(o, T)
        z = torch.maximum((b - a)[i, k, 1], (b - a)[i, k, 0] * s.CH / s.CW) / 2 * (1.2 + (torch.rand(len(i), device=x.device) - .5) * .2); C = C + (torch.rand_like(C) - .5) * 6; r, h = s.sppe(s.crop(x, i, C, z)); y = (p[i, k] - C[:, None]) / z[:, None, None]; hy, hx = torch.meshgrid(torch.linspace(-1, 1, h.shape[-2], device=x.device), torch.linspace(-1, 1, h.shape[-1], device=x.device) * s.CW / s.CH, indexing="ij"); G = torch.exp(-((hx - y[..., 0, None, None]) ** 2 + (hy - y[..., 1, None, None]) ** 2) / (2 * .1 ** 2)); G = (G / G.sum((-1, -2), keepdim=True).clamp(min=1e-6)).flatten(2); return det + 5 * (r - y).abs().mean() + .5 * F.kl_div(h.flatten(2).log_softmax(-1), G, reduction="none").sum(-1).mean()

    def decode(s, x):
        f = s.f(x); h, w = s.h(f), s.w(f); I, C, Z = [], [], []
        for n in range(len(x)):
            for a in peaks(F.avg_pool2d(h[n:n + 1], 3, 1, 1)[0], 5, .3)[0][0]:
                i, j = min(H // 4 - 1, max(0, int(round(a[1])))), min(W // 4 - 1, max(0, int(round(a[0])))); o = w[n, :, i, j].tolist(); I.append(n); C.append([j * 4 + 1.5 + o[0] * 4, i * 4 + 1.5 + o[1] * 4]); Z.append(max(8., max(o[3], o[2] * s.CH / s.CW) * 64 / 2 * 1.2))
        out = [[] for _ in range(len(x))]
        if I:
            c, z = torch.tensor(C, device=x.device), torch.tensor(Z, device=x.device); r = (s.sppe(s.crop(x, torch.tensor(I, device=x.device), c, z))[0] * z[:, None, None] + c[:, None]).cpu().numpy()
            for n, a in zip(I, r):
                if all(np.linalg.norm(a - b, axis=-1).mean() > 6 for b in out[n]):
                    out[n].append(a)
        return [np.array(o).reshape(-1, J, 2) for o in out]


# ---------------------------------------------------------------- video
class DCPose(nn.Module):                        # shared backbone; temporal merger of three heat-map sets, residual fusion, multi-dilation correction
    metric, bs, test = "PCK_0.1", 24, 1024

    def __init__(s, c=32):
        super().__init__(); s.bk = Q.SimpleBaseline(c); s.m = nn.Sequential(cbr(3 * J, 64), Rb(64), nn.Conv2d(64, J, 1)); s.r = nn.Sequential(cbr(2 * J, 64), Rb(64)); s.d = nn.ModuleList(nn.Conv2d(64 + J, 32, 3, 1, k, dilation=k) for k in (1, 3, 6, 9)); s.o = nn.Sequential(nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, J, 1))

    def data(s, B, g, dev):
        h, w = Q.H, Q.W; r = rnd(g, dev); a, b = Q.tree2d(B, g, dev), Q.tree2d(B, g, dev); mid = a; d = (b - a) * .18; f = [mid - d, mid, mid + d]; st = g.get_state(); X = []
        for q in f:
            g.set_state(st); X.append(Q.render(q, g))
        c = r(B, 2) * torch.tensor([w * .6, h * .7], device=dev) + torch.tensor([w * .2, h * .15], device=dev); yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij"); m = ((xx - c[:, 0, None, None]).abs() < 18) & ((yy - c[:, 1, None, None]).abs() < 22); X[1] = torch.where(m[:, None], (bg(B, h, w, r) - .5) * 2, X[1]); return torch.stack(X, 1), mid

    def maps(s, x):
        B = len(x); h = s.bk.maps(x.flatten(0, 1))[-1].view(B, 3, J, *[Q.H // 4, Q.W // 4]); m = s.m(h.flatten(1, 2)) + h[:, 1]; r = s.r(torch.cat([h[:, 1] - h[:, 0], h[:, 2] - h[:, 1]], 1)); z = torch.cat([r, m], 1); return h, m + s.o(torch.cat([d(z) for d in s.d], 1))

    def loss(s, x, p):
        h, o = s.maps(x); t = s.bk.tgt(p); return 100 * (F.mse_loss(o, t) + .5 * F.mse_loss(h[:, 1], t))

    def forward(s, x):
        o = s.maps(x)[1]; b = s.bk.maps; s.bk.maps = lambda _: [o]
        try:
            return s.bk(x)
        finally:
            del s.bk.maps

    def evaluate(s, T, g, dev):
        q = torch.cat([s(x) for x, _ in T]); y = torch.cat([p for _, p in T]); m = Q.tree2d(4096, g, dev).mean(0, keepdim=True); z = (y[..., 1].amax(1) - y[..., 1].amin(1))[:, None]; k = lambda a: ((a - y).norm(dim=-1) < .1 * z).float().mean().item(); r = k(m); return k(q), r, r + .2


# ---------------------------------------------------------------- hands
BN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def rot(a):                                     # B,3 Euler angles
    c, s = a.cos(), a.sin(); o, z = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0]); m = lambda *v: torch.stack(v, -1).view(-1, 3, 3); return m(c[:, 2], -s[:, 2], z, s[:, 2], c[:, 2], z, z, z, o) @ m(c[:, 1], z, s[:, 1], z, o, z, -s[:, 1], z, c[:, 1]) @ m(o, z, z, z, c[:, 0], -s[:, 0], z, s[:, 0], c[:, 0])


def r6(v):
    a = F.normalize(v[..., :3], dim=-1); b = F.normalize(v[..., 3:] - (a * v[..., 3:]).sum(-1, keepdim=True) * a, dim=-1); return torch.stack([a, b, torch.linalg.cross(a, b, dim=-1)], -1)


def hand(B, g, dev):                            # canonical 21 joints (palm in the xy plane, fingers towards +y), rotation; unit = middle finger length
    r = rnd(g, dev); az = torch.tensor([50., 20, 2, -14, -30], device=dev) * math.pi / 180; pl = torch.tensor([.45, .95, .95, .9, .82], device=dev); sl = torch.tensor([[.42, .32, .26], [.45, .28, .2], [.5, .32, .22], [.46, .3, .21], [.36, .22, .18]], device=dev); a = az + (r(B, 5) - .5) * .3; base = r(B, 1) * .7; fl = (base + (r(B, 5) - .3) * .9).clamp(0, 1.4); fl[:, 0] *= .5; p = [torch.zeros(B, 5, 3, device=dev)]; q = torch.stack([a.sin(), a.cos(), 0 * a], -1); p.append(q * pl[:, None]); t = 0 * a
    for k in range(3):
        t = t + fl * (.9 if k else 1.) ; p.append(p[-1] + sl[:, k, None] * torch.stack([a.sin() * t.cos(), a.cos() * t.cos(), t.sin()], -1))
    j = torch.cat([p[0][:, :1], torch.stack(p[1:], 2).flatten(1, 2)], 1); e = (r(B, 3) * 2 - 1) * torch.tensor([1., 1., 1.2], device=dev); return j, rot(e)


class Hand(nn.Module):
    metric, test = "MPJPE_skill", 2048

    def evaluate(s, T, g, dev):
        q = torch.cat([s.predict(*t) for t in T]); y = torch.cat([t[-1] for t in T]); j, R = hand(8192, g, dev); m = (j @ R.transpose(1, 2)).mean(0, keepdim=True); e, r = (q - y).norm(dim=-1).mean().item(), (m - y).norm(dim=-1).mean().item(); return 1 - e / r, 0., .3


class SA(nn.Module):                            # set abstraction on the first n points (the input order is random), k nearest neighbours
    def __init__(s, n, k, i, o):
        super().__init__(); s.n, s.k = n, k; s.f = nn.Sequential(nn.Conv2d(i + 3, o // 2, 1, bias=False), nn.BatchNorm2d(o // 2), nn.ReLU(), nn.Conv2d(o // 2, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

    def forward(s, p, f, c=None):
        c = p[:, :s.n] if c is None else c; i = torch.cdist(c, p).topk(s.k, 2, largest=False)[1]; g = lambda v: v.gather(1, i.flatten(1)[..., None].expand(-1, -1, v.shape[-1])).view(*i.shape, -1); return c, s.f(torch.cat([g(p) - c[:, :, None], g(f)], -1).permute(0, 3, 1, 2)).amax(-1).transpose(1, 2)


class HandPointNet(Hand):                       # points and normals in the oriented bounding box, hierarchical PointNet, fingertip refinement network
    bs = 64

    def __init__(s):
        super().__init__(); s.a, s.b = SA(256, 32, 6, 128), SA(64, 32, 128, 256); s.c = nn.Sequential(nn.Linear(259, 512), nn.ReLU(), nn.Linear(512, 512)); s.o = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 63)); s.t = SA(5, 48, 6, 128); s.r = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3))

    def data(s, B, g, dev):
        j, R = hand(B, g, dev); y = j @ R.transpose(1, 2); r = rnd(g, dev); n = 512; k = (r(B, n) * 20).long(); b = torch.tensor(BN, device=dev)[k]; G = lambda i: y.gather(1, i[..., None].expand(-1, -1, 3)); a, c = G(b[..., 0]), G(b[..., 1]); d = F.normalize(c - a, dim=-1); u = torch.randn(B, n, 3, device=dev, generator=g); u = F.normalize(u - (u * d).sum(-1, keepdim=True) * d, dim=-1); u = torch.where(u[..., 2:] > 0, -u, u); x = a + (c - a) * r(B, n, 1) + u * .1 + torch.randn(B, n, 3, device=dev, generator=g) * .01; return torch.cat([x, u], -1), y

    def obb(s, x):
        p = x[..., :3]; c = p.mean(1, keepdim=True); q = p - c; _, V = torch.linalg.eigh((q.transpose(1, 2) @ q).float() / p.shape[1]); V = V.flip(-1); k = ((q @ V) ** 3).mean(1).sign(); k = torch.where(k == 0, 1., k); V = V * k[:, None]; V = torch.stack([V[..., 0], V[..., 1], torch.linalg.cross(V[..., 0], V[..., 1], dim=-1)], -1); return c, V

    def net(s, x):
        c, V = s.obb(x); p, u = (x[..., :3] - c) @ V, x[..., 3:] @ V; f = torch.cat([p, u], -1); a, h = s.a(p, f); a, h = s.b(a, h); y = s.o(s.c(torch.cat([a, h], -1)).amax(1)).view(-1, 21, 3); tp = y[:, [4, 8, 12, 16, 20]].detach(); z = tp + s.r(s.t(p, f, tp)[1]); return y, z, c, V

    def loss(s, x, y):
        q, z, c, V = s.net(x); t = (y - c) @ V; return (q - t).norm(dim=-1).mean() + .5 * (z - t[:, [4, 8, 12, 16, 20]]).norm(dim=-1).mean()

    def predict(s, x, y):
        q, z, c, V = s.net(x); q = q.clone(); q[:, [4, 8, 12, 16, 20]] = z; return q @ V.transpose(1, 2) + c


class HandRGB(Hand):                            # HandSegNet -> crop -> PoseNet heat maps -> PosePrior: canonical 3D pose and viewpoint
    bs, S = 32, 96

    def __init__(s, c=32):
        super().__init__(); s.sg = nn.Sequential(cbr(3, c, 3, 2), Rb(c, 2 * c, 2), Rb(2 * c, 2 * c), up(2 * c, c), nn.Conv2d(c, 1, 1)); s.b = back(c); s.u = nn.Sequential(up(8 * c, 128), up(128, 96), up(96, 96), nn.Conv2d(96, 21, 1)); s.pr = nn.ModuleList(nn.Sequential(cbr(21, 32, 3, 2), cbr(32, 64, 3, 2), nn.Flatten(), nn.Linear(64 * 16, 512), nn.ReLU(), nn.Dropout(.1), nn.Linear(512, o)) for o in (63, 6))

    def data(s, B, g, dev):
        r = rnd(g, dev); j, R = hand(B, g, dev); y = j @ R.transpose(1, 2); z = r(B, 1, 1) * 8 + 20; o = (y[..., :2].amin(1, keepdim=True) + y[..., :2].amax(1, keepdim=True)) / 2; uv = (y[..., :2] - o) * z + s.S / 2 + (r(B, 1, 2) - .5) * 24; i, k = [a for a, _ in BN], [b for _, b in BN]; dp = (y[:, i, 2] + y[:, k, 2]) / 2; od = dp.argsort(1, descending=True); sk = r(B, 1, 3) * .5 + .4; sh = (1 - .25 * (dp - dp.amin(1, keepdim=True)) / 2)[..., None]; fc = torch.linspace(-.12, .12, 5, device=dev).repeat_interleave(4)[None, :, None]; col = (sk * sh + fc).clamp(0, 1); G = lambda v: v.gather(1, od[..., None].expand(-1, -1, v.shape[-1])); wd = torch.tensor([.17, .11, .1, .09], device=dev).repeat(5)[None] * z[..., 0]
        A, C, wd = G(uv[:, i]), G(uv[:, k]), wd.gather(1, od); x = strokes(bg(B, s.S, s.S, r), A, C, wd, G(col)); m = strokes(torch.zeros(B, 1, s.S, s.S, device=dev), A, C, wd, torch.ones(B, 20, 1, device=dev)); return (x + torch.randn(x.shape, device=dev, generator=g) * .03 - .5) * 2, m, uv, j, R, y

    def box(s, m):                              # centre and half size of a mask
        w = (m > .5).float()[:, 0]; t = torch.arange(s.S, device=m.device).float(); a, b = w.sum(1), w.sum(2); n = a.sum(1, keepdim=True).clamp(min=1); c = torch.stack([(a * t).sum(1), (b * t).sum(1)], 1) / n; v = torch.stack([(a * (t - c[:, :1]) ** 2).sum(1), (b * (t - c[:, 1:]) ** 2).sum(1)], 1) / n; return c, (v.amax(1).sqrt() * 2.6).clamp(12, 60)

    def rest(s, x, c, z):
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 128, device=x.device), torch.linspace(-1, 1, 128, device=x.device), indexing="ij"); q = c[:, None, None] + torch.stack([xx, yy], -1) * z[:, None, None, None]; y = F.grid_sample(x, (q + .5) * 2 / s.S - 1, align_corners=False)
        for b in s.b:
            y = b(y)
        h = s.u(y); e = F.avg_pool2d(h, 2); return h, s.pr[0](e).view(-1, 21, 3), r6(s.pr[1](e))

    def loss(s, x, m, uv, j, R, y):
        l = F.interpolate(s.sg(x), size=(s.S, s.S), mode="bilinear"); c, z = s.box(m); c = c + (torch.rand_like(c) - .5) * 4; z = z * (1 + (torch.rand_like(z) - .5) * .15); h, k, V = s.rest(x, c, z); q = ((uv - c[:, None]) / z[:, None, None] + 1) / 2 * 32 - .5; yy, xx = torch.meshgrid(torch.arange(32, device=x.device), torch.arange(32, device=x.device), indexing="ij"); t = torch.exp(-((xx - q[..., 0, None, None]) ** 2 + (yy - q[..., 1, None, None]) ** 2) / 4.5); return F.binary_cross_entropy_with_logits(l, (m > .5).float()) + 100 * F.mse_loss(h, t) + 3 * (k - j).norm(dim=-1).mean() + 2 * (V - R).abs().mean()

    def predict(s, x, *_):
        l = F.interpolate(s.sg(x), size=(s.S, s.S), mode="bilinear"); _, k, V = s.rest(x, *s.box(l.sigmoid())); return k @ V.transpose(1, 2)


# ---------------------------------------------------------------- object 6D pose (ray-cast ellipsoid objects)
class Obj(nn.Module):
    bs, test, S, FO = 32, 1024, 64, 3.6         # crop size, focal length in units of the half crop

    def shape(s, B, g, dev, vary):              # five coloured ellipsoids: asymmetric "aeroplane/animal"-like body, diameter ~ 1
        c = torch.tensor([[0, 0, 0], [.36, .08, 0], [-.3, .16, .02], [.05, -.05, .25], [.1, -.22, -.12]], device=dev).expand(B, -1, -1).clone(); r = torch.tensor([[.32, .15, .13], [.14, .13, .1], [.07, .2, .06], [.09, .05, .2], [.07, .14, .07]], device=dev).expand(B, -1, -1).clone(); k = torch.tensor([[.8, .3, .2], [.2, .6, .8], [.9, .8, .2], [.3, .8, .3], [.6, .3, .8]], device=dev).expand(B, -1, -1).clone()
        if vary:
            q = rnd(g, dev); c = c * (q(B, 5, 3) * .4 + .8); r = r * (q(B, 5, 3) * .5 + .75); k = (k + (q(B, 5, 3) - .5) * .4).clamp(0, 1)
        return c, r, k

    def cast(s, B, g, dev, vary=False):
        q = rnd(g, dev); c, r, k = s.shape(B, g, dev, vary); R = rot((q(B, 3) * 2 - 1) * torch.tensor([math.pi, 1.2, math.pi], device=dev)); z = q(B) * 1.2 + 2.2; t = torch.stack([(q(B) - .5) * .5, (q(B) - .5) * .5, z], 1); a = (torch.arange(s.S, device=dev) + .5) * 2 / s.S - 1; yy, xx = torch.meshgrid(a, a, indexing="ij"); d = torch.stack([xx / s.FO, yy / s.FO, torch.ones_like(xx)], -1).view(1, -1, 3).expand(B, -1, -1); O = -(t[:, None] @ R); D = d @ R
        o = (O[:, :, None] - c[:, None]) / r[:, None]; e = D[:, :, None] / r[:, None]; A, b, C = (e * e).sum(-1), (e * o).sum(-1), (o * o).sum(-1) - 1; dl = b * b - A * C; u = torch.where(dl > 0, (-b - dl.clamp(min=0).sqrt()) / A, 1e3); dp, i = u.min(-1); m = dp < 1e2; X = O + D * dp[..., None]; G = lambda v: v.gather(1, i[..., None].expand(-1, -1, 3)); n = F.normalize((X - G(c)) / G(r) ** 2, dim=-1); L = F.normalize(torch.randn(B, 1, 3, device=dev, generator=g) * .5 + torch.tensor([0., -.5, -1.], device=dev), dim=-1); sh = ((n @ R.transpose(1, 2)) * L).sum(-1, keepdim=True).clamp(0, 1) * .7 + .35; im = torch.where(m[..., None], (G(k) * sh).clamp(0, 1), bg(B, s.S, s.S, q).flatten(2).transpose(1, 2)); im = im + torch.randn(im.shape, device=dev, generator=g) * .02
        v = lambda w: w.transpose(1, 2).view(B, -1, s.S, s.S); return (v(im) - .5) * 2, v(m[..., None].float()), v(X * m[..., None]), v((dp * m)[..., None]), R, t


class GDRNet(Obj):                              # dense 2D-3D map, visible mask and surface regions -> Patch-PnP -> 6D rotation, scale-invariant translation
    metric = "ADD_0.1d"

    def __init__(s, c=32):
        super().__init__(); s.f = Fpn(96, c); s.u = nn.Sequential(up(96, 96), Rb(96), nn.Conv2d(96, 4 + 8, 1)); s.pnp = nn.Sequential(cbr(14, 96, 3, 2), cbr(96, 128, 3, 2), cbr(128, 128, 3, 2), nn.Flatten(), nn.Linear(2048, 256), nn.ReLU()); s.R, s.t = nn.Linear(256, 6), nn.Linear(256, 3); s.an = nn.Parameter(torch.tensor([[x, y, z] for x in (-.25, .25) for y in (-.12, .12) for z in (-.12, .12)]), requires_grad=False)

    def data(s, B, g, dev):
        return s.cast(B, g, dev)

    def net(s, x):
        m = s.u(s.f(x)); h = m.shape[-1]; a = (torch.arange(h, device=x.device) + .5) * 2 / h - 1; yy, xx = torch.meshgrid(a, a, indexing="ij"); u = torch.stack([xx, yy])[None].expand(len(x), -1, -1, -1); e = s.pnp(torch.cat([m[:, :3], u, m[:, 4:].softmax(1), m[:, 3:4].sigmoid()], 1)); q = s.t(e); z = 2.8 + q[:, 2]; c = q[:, :2] / 4; t = torch.stack([c[:, 0] * z / s.FO, c[:, 1] * z / s.FO, z], 1); ray = F.normalize(t, dim=1); al = r6(s.R(e)); k = torch.tensor([0., 0, 1], device=x.device).expand_as(ray); v = torch.linalg.cross(k, ray, dim=1); V = torch.zeros(len(x), 3, 3, device=x.device); V[:, 0, 1], V[:, 0, 2], V[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]; V = V - V.transpose(1, 2); E = torch.eye(3, device=x.device) + V + V @ V / (1 + ray[:, 2])[:, None, None]; return m, E @ al, t, c, z   # allocentric -> egocentric

    def pts(s, dev):
        c, r, _ = s.shape(1, None, dev, False); a = torch.randn(5, 60, 3, generator=torch.Generator().manual_seed(1)).to(dev); return (c[0, :, None] + F.normalize(a, dim=-1) * r[0, :, None]).flatten(0, 1)

    def loss(s, x, m, X, dp, R, t):
        o, r, T, c, z = s.net(x); k = s.S // o.shape[-1]; m, X = m[:, :, k // 2::k, k // 2::k], X[:, :, k // 2::k, k // 2::k]; n = m.sum().clamp(min=1); rg = torch.cdist(X.flatten(2).transpose(1, 2), s.an[None].expand(len(x), -1, -1)).argmin(2).view(len(x), *m.shape[-2:]); p = s.pts(x.device); return 10 * ((o[:, :3] - X).abs() * m).sum() / n + F.binary_cross_entropy_with_logits(o[:, 3:4], m) + .2 * (F.cross_entropy(o[:, 4:], rg, reduction="none") * m[:, 0]).sum() / n + 5 * (p @ r.transpose(1, 2) - p @ R.transpose(1, 2)).abs().mean() + 2 * (c - t[:, :2] * s.FO / t[:, 2:]).abs().mean() + (z - t[:, 2]).abs().mean()

    def evaluate(s, T, g, dev):
        p = s.pts(dev); dm = torch.cdist(p, p).max(); A = lambda R, t, R2, t2: ((p @ R.transpose(1, 2) + t[:, None] - p @ R2.transpose(1, 2) - t2[:, None]).norm(dim=-1).mean(1) < .1 * dm).float(); v, r = [], []; C = s.cast(64, g, dev); a = torch.zeros(64, device=dev)
        for x, m, X, d, R, t in T:
            _, q, u, _, _ = s.net(x); v.append(A(q, u, R, t)); a += torch.stack([A(R1[None].expand_as(R), t1[None].expand_as(t), R, t).sum() for R1, t1 in zip(C[4], C[5])])
        r = (a.max() / sum(len(q[0]) for q in T)).item(); return torch.cat(v).mean().item(), r, r + .2


class NOCS(Obj):                                # per-pixel normalised object coordinates as 32-bin classification + mask; pose by a robust similarity fit to the depth
    metric = "10deg_0.1d"

    def __init__(s, c=32):
        super().__init__(); s.b = back(c); s.l = nn.ModuleList(nn.Conv2d(k * c, 96, 1) for k in (1, 2, 4)); s.u = nn.ModuleList([up(8 * c, 96), up(96, 96), up(96, 96), up(96, 96)]); s.o = nn.Conv2d(96, 97, 1); s.bn = nn.Parameter((torch.arange(32) + .5) / 32 * 1.4 - .7, requires_grad=False)

    def data(s, B, g, dev):
        return s.cast(B, g, dev, True)

    def net(s, x):
        f = []
        for b in s.b:
            x = b(x); f.append(x)
        x = s.u[0](x) + s.l[2](f[2]); x = s.u[1](x) + s.l[1](f[1]); x = s.u[2](x) + s.l[0](f[0]); return s.o(F.interpolate(s.u[3](x), scale_factor=2, mode="bilinear"))

    def loss(s, x, m, X, dp, R, t):
        o = s.net(x); y = ((X + .7) / 1.4 * 32).long().clamp(0, 31); l = F.cross_entropy(o[:, 1:].view(len(x), 32, 3, s.S, s.S), y, reduction="none"); return F.binary_cross_entropy_with_logits(o[:, :1], m) + (l * m).sum() / m.sum().clamp(min=1) / 3

    def fit(s, x, dp):
        o = s.net(x); w = ((o[:, 0].sigmoid() > .5) & (dp[:, 0] > 0)).flatten(1).double(); q = (o[:, 1:].view(len(x), 32, 3, -1).softmax(1) * s.bn[None, :, None, None]).sum(1).transpose(1, 2).double(); a = (torch.arange(s.S, device=x.device) + .5) * 2 / s.S - 1; yy, xx = torch.meshgrid(a, a, indexing="ij"); Y = (torch.stack([xx / s.FO, yy / s.FO, torch.ones_like(xx)], -1).view(1, -1, 3) * dp.flatten(1)[..., None]).double()
        for _ in range(6):                      # iteratively re-weighted Umeyama fit
            n = w.sum(1).clamp(min=1e-3)[:, None]; mq, mY = (w[..., None] * q).sum(1) / n, (w[..., None] * Y).sum(1) / n; A, B = q - mq[:, None], Y - mY[:, None]; U, S, Vh = torch.linalg.svd((w[..., None] * B).transpose(1, 2) @ A / n[..., None] + 1e-9 * torch.eye(3, device=x.device)); D = torch.ones_like(S); D[:, 2] = torch.det(U @ Vh).sign(); R = (U * D[:, None]) @ Vh; k = (S * D).sum(1) / ((w * (A ** 2).sum(-1)).sum(1) / n[:, 0]).clamp(min=1e-6); t = mY - k[:, None] * (R @ mq[..., None])[..., 0]; e = (Y - (k[:, None, None] * (q @ R.transpose(1, 2)) + t[:, None])).norm(dim=-1); w = (w > 0).double() / (1 + (e / .04) ** 2) ** 2
        return R.float(), t.float()

    def evaluate(s, T, g, dev):
        ok = lambda R, t, R2, t2: ((((R.transpose(-1, -2) @ R2).diagonal(dim1=-1, dim2=-2).sum(-1) - 1) / 2).clamp(-1, 1).acos() < 10 * math.pi / 180) & ((t - t2).norm(dim=-1) < .1); v = []; C = s.cast(64, g, dev); a = torch.zeros(64, device=dev)
        for x, m, X, d, R, t in T:
            v.append(ok(*s.fit(x, d), R, t).float()); a += ok(C[4][:, None], C[5][:, None], R[None], t[None]).float().sum(1)
        r = (a.max() / sum(len(q[0]) for q in T)).item(); return torch.cat(v).mean().item(), r, r + .2


MO = {"openpose": OpenPose, "higherhrnet": HigherHRNet, "dekr": DEKR, "petr": PETR, "edpose": EDPose, "alphapose": AlphaPose, "dcpose": DCPose, "handpointnet": HandPointNet, "handrgb": HandRGB, "gdrnet": GDRNet, "nocs": NOCS}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=list(MO)); ap.add_argument("--name", required=True); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--ntest", type=int, default=0); a = ap.parse_args(); M = MO[a.model]

    def body(job):
        torch.manual_seed(P.SEED); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); g, gt = torch.Generator(dev).manual_seed(P.SEED), torch.Generator(dev).manual_seed(12345); net = M().to(dev); lr = 4e-4 if a.model in ("petr", "edpose") else 1e-3; opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr, weight_decay=1e-4); n = a.ntest or M.test
        with torch.no_grad():
            T = [net.data(32, gt, dev) for _ in range(n // 32)]
        job.extra(params=sum(p.numel() for p in net.parameters()), data="synthetic", light_reimplementation=True, seed=P.SEED, bs=M.bs); t0 = time.time(); st = 0
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            z = max(st / a.steps, (time.time() - t0) / (a.minutes * 60)); opt.param_groups[0]["lr"] = lr * min(1., (st + 1) / 200) * (.5 + .5 * math.cos(math.pi * z)) + 1e-6
            with torch.no_grad():
                b = net.data(M.bs, g, dev)
            l = net.loss(*b); opt.zero_grad(set_to_none=True); l.backward(); q = nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if not torch.isfinite(q):
                job.finish(None, "fail", "non_finite_gradient"); return
            opt.step(); job.log_step(st, 0, l.item()); st += 1
            if st % 500 == 0:
                print(st, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval(); torch.save(net.state_dict(), job.dir / "model.pth")
        with torch.no_grad():
            v, r, m = net.evaluate(T, g, dev)
        job.res["criteria"]["metric_min"] = round(m, 4); job.res["baseline"] = r; job.extra(simple_reference=r, train_min=round((time.time() - t0) / 60, 1)); job.finish(float(v))
    P.run_guarded(lambda: P.Job(a.name, "POSE", "S-train", M.metric, baseline=0., criteria={"loss_drop": .8, "metric_min": .3}), body)
