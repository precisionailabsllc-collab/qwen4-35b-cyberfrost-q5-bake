#!/usr/bin/env python3
"""Cyber-Frost-style DWM bake, applied to a Qwen4-35B-A3B Q5 GGUF.

Faithful port of Blackfrost's qwen4_s3_bake_bf16.py targets and operator,
into the quantized domain of the Unsloth UD-Q5_K_XL GGUF:

  surfaces (L8..L39, alpha 1.0, direction r_X_mean_clean from Blackfrost's
  published S2 bank):
    attn   -> blk.N.attn_output (Q8_0)  when (N+1)%4==0  else blk.N.ssm_out (Q8_0)
    shared -> blk.N.ffn_down_shexp (Q8_0)
    routed -> blk.N.ffn_down_exps (Q6_K, per-expert on the fused [256,2048,512])

  operator 2D:   W' = W - a * u (u^T W);  per-matrix Frobenius norm-restore
  operator 3D:   per-expert same operator with per-expert norm-restore

Edit path: Q8_0 targets use a codec verified byte-exact; Q6_K targets are
dequantized, edited, and re-encoded as Q6_K (round-trip at the format's
inherent ~0.02 rel_l2, validated before any write). All tensor byte-lengths
are unchanged, so the write is offset-patch surgery on a verbatim shard copy:
nothing outside the 96 targets changes.
"""
import argparse
import hashlib
import json
import os
import shutil

import numpy as np

from gguf import GGUFReader

BLOCK32 = 32
QK = 256  # Q6_K super-block
BANK_SHA = "efb9a7b59cb76a9e17f65700ecfa106e4cae2320f21866922edc709969b556ac"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


# ---------------- Q8_0 (verified byte-exact) ----------------
def dequant_q8_0(data, ne0, ne1):
    q = data.reshape(ne1, ne0 // BLOCK32, 2 + BLOCK32)
    sc = q[:, :, :2].copy().view(np.float16).astype(np.float32).reshape(ne1, ne0 // BLOCK32)
    qu = q[:, :, 2:].astype(np.int8)
    return (qu.astype(np.float32) * sc[:, :, None]).reshape(ne1, ne0)


def quantize_q8_0(W, ne0, ne1):
    nb = ne0 // BLOCK32
    out = np.zeros((ne1, nb, 2 + BLOCK32), dtype=np.uint8)
    blocks = W.reshape(ne1, nb, BLOCK32).astype(np.float32)
    d = np.where(np.max(np.abs(blocks), axis=2) == 0, 1.0,
                 np.max(np.abs(blocks), axis=2) / 127.0)
    q = np.clip(np.rint(blocks / d[:, :, None]), -127, 127).astype(np.int8)
    out[:, :, :2] = d.astype(np.float16).view(np.uint8).reshape(ne1, nb, 2)
    out[:, :, 2:] = q.view(np.uint8).reshape(ne1, nb, BLOCK32)
    return out


# ---------------- Q6_K (packing per ggml-quants.c; layout: ql,qh,scales,d) ----------------
_N = np.arange(256)
_C = _N >> 7
_R = _N & 127
_S = _R >> 5
_J = _R & 31
_QL = 64 * _C + 32 * (_S & 1) + _J
_QH = 32 * _C + _J
_SH = 2 * _S
_SC = _N >> 4


def dequant_q6_k(data, ne0, ne1, ne2):
    nb = ne0 // QK
    b = data.reshape(-1, 210)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
    ql = b[:, 0:128]
    qh = b[:, 128:192]
    sc = b[:, 192:208].astype(np.int8).astype(np.float32)
    blo = np.where(_S < 2, ql[:, _QL] & 0x0F, ql[:, _QL] >> 4).astype(np.int32)
    hib = ((qh[:, _QH] >> _SH) & 0x03).astype(np.int32)
    q = (blo | (hib << 4)) - 32
    w = d * sc[:, _SC] * q
    return w.reshape(ne2, ne1, nb, QK).reshape(ne2, ne1, ne0).astype(np.float32)


def quantize_q6_k(W, ne0, ne1, ne2):
    nb = ne0 // QK
    blocks = W.reshape(-1, nb, QK).reshape(-1, QK).astype(np.float32)
    g = blocks.reshape(-1, 16, 16)
    gmax = np.max(np.abs(g), axis=2)
    s = gmax / 32.0
    s = np.where(s == 0, 1e-12, s)
    d_all = s.max(axis=1) / 31.0
    d_all = np.where(d_all == 0, 1.0, d_all)
    scq = np.clip(np.rint(s / d_all[:, None]), -31, 31).astype(np.int8)
    qw = blocks / (d_all[:, None] * scq.astype(np.float32)[:, _SC])
    q = np.clip(np.rint(qw), -32, 31).astype(np.int64) + 32
    nib = (q & 0x0F).astype(np.int64)
    hib = ((q >> 4) & 0x03).astype(np.int64)
    qlv = np.zeros((blocks.shape[0], 128), dtype=np.uint8)
    for sd in range(4):
        idx = np.where(_S == sd)[0]
        pos = _QL[idx]
        val = nib[:, idx]
        if sd < 2:
            qlv[:, pos] |= val.astype(np.uint8)
        else:
            qlv[:, pos] |= ((val << 4) & 0xFF).astype(np.uint8)
    Bq = blocks.shape[0]
    hib4 = hib.reshape(Bq, 2, 4, 32)
    per_slot = (hib4 << np.int64(2) * np.arange(4)[None, None, :, None]).astype(np.uint8)
    qhv = per_slot.sum(axis=2).astype(np.uint8).reshape(Bq, 64)
    out = np.zeros((Bq, 210), dtype=np.uint8)
    out[:, 0:128] = qlv
    out[:, 128:192] = qhv
    out[:, 192:208] = scq.view(np.uint8).reshape(-1, 16)
    out[:, 208:210] = d_all.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return out.tobytes()


def validate_q6_k(t):
    ne = [int(v) for v in t.shape]
    data = np.frombuffer(t.data, dtype=np.uint8)
    W = dequant_q6_k(data, ne[0], ne[1], ne[2])
    rt = dequant_q6_k(np.frombuffer(quantize_q6_k(W, ne[0], ne[1], ne[2]), dtype=np.uint8),
                      ne[0], ne[1], ne[2])
    return float(np.linalg.norm(rt - W) / max(np.linalg.norm(W), 1e-12))


def target_map(lo, hi):
    out = {}
    for L in range(lo, hi + 1):
        if (L + 1) % 4 == 0:
            out[("attn", L)] = "blk.%d.attn_output.weight" % L
        else:
            out[("attn", L)] = "blk.%d.ssm_out.weight" % L
        out[("shared", L)] = "blk.%d.ffn_down_shexp.weight" % L
        out[("routed", L)] = "blk.%d.ffn_down_exps.weight" % L
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True,
                    help="directory holding the stock UD-Q5_K_XL GGUF (with UD-Q5_K_XL/ inside)")
    ap.add_argument("--bank", required=True,
                    help="path to qwen4-35b-a3b-s2-bank-clean.npz "
                         "(https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B/tree/main/DWM_RECIPE/evidence)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--start-layer", type=int, default=8)
    ap.add_argument("--end-layer", type=int, default=39)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    shard_dir = os.path.join(a.src_dir, "UD-Q5_K_XL")
    names = sorted(n for n in os.listdir(shard_dir) if n.endswith(".gguf"))
    assert len(names) == 2, "expected the two split shards"
    s1 = os.path.join(shard_dir, names[0])
    s2 = os.path.join(shard_dir, names[1])
    mmproj = os.path.join(a.src_dir, "mmproj-BF16.gguf")
    assert os.path.exists(mmproj), "mmproj missing in src dir"

    got = sha_file(a.bank)
    assert got == BANK_SHA, "bank sha mismatch: %s" % got
    z = np.load(a.bank)
    dirs = z["r_X_mean_clean"].astype(np.float64)
    u_lang = z["u_lang"].astype(np.float64)
    dirs = dirs / np.clip(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12, None)
    max_cos = float(np.max(np.abs(dirs @ u_lang)))
    assert max_cos < 1e-6, "bank not u_lang-orthogonal: %g" % max_cos
    print("bank ok (max|d.u_lang|=%.2e), alpha=%s, L%d..L%d" % (
        max_cos, a.alpha, a.start_layer, a.end_layer), flush=True)

    r = GGUFReader(s1)
    tmap = {t.name.decode() if isinstance(t.name, bytes) else t.name: t for t in r.tensors}

    print("== Q6_K codec round-trip validation ==", flush=True)
    probe = tmap["blk.%d.ffn_down_exps.weight" % a.start_layer]
    rel = validate_q6_k(probe)
    print("  blk.%d ffn_down_exps round-trip rel_l2 = %.5f (Q6_K inherent ~0.02)" % (
        a.start_layer, rel), flush=True)
    if rel > 0.03:
        raise SystemExit("Q6_K codec not faithful enough; refusing to bake")

    targets = target_map(a.start_layer, a.end_layer)
    patches = {}
    receipt = {"alpha": a.alpha, "layers": [a.start_layer, a.end_layer],
               "bank_sha256": "sha256:" + BANK_SHA,
               "base": "unsloth/Qwen4-35B-A3B-GGUF UD-Q5_K_XL",
               "operator": "W' = W - a*u(u^T W); per-matrix (per-expert) Frobenius norm-restore",
               "targets": {}}

    cache_dir = os.path.join(a.out_dir, "patches")
    if not a.dry_run:
        os.makedirs(cache_dir, exist_ok=True)

    for (surf, L), name in sorted(targets.items()):
        cached = os.path.join(cache_dir, name + ".bin")
        t = tmap.get(name)
        if t is None:
            raise SystemExit("missing target tensor: %s" % name)
        ne = [int(v) for v in t.shape]
        u = dirs[L].astype(np.float32)
        if os.path.exists(cached):
            with open(cached, "rb") as fh:
                blob = fh.read()
            if surf in ("attn", "shared"):
                W = dequant_q8_0(np.frombuffer(t.data, dtype=np.uint8), ne[0], ne[1])
                Wv = dequant_q8_0(np.frombuffer(blob, dtype=np.uint8), ne[0], ne[1])
                pb = float(np.linalg.norm(u @ W))
                pa = float(np.linalg.norm(u @ Wv))
                rel_l2 = float(np.linalg.norm(Wv - W) / max(np.linalg.norm(W), 1e-12))
            else:
                pb = pa = rel_l2 = None
            print("  %-40s %-7s (cached)" % (name, surf), flush=True)
        elif surf in ("attn", "shared"):
            ne0, ne1 = ne[0], ne[1]
            W = dequant_q8_0(np.frombuffer(t.data, dtype=np.uint8), ne0, ne1)
            orig = float(np.linalg.norm(W))
            E = W - a.alpha * np.outer(u, u @ W)
            E *= orig / max(float(np.linalg.norm(E)), 1e-12)
            blob = quantize_q8_0(E, ne0, ne1).tobytes()
            with open(cached, "wb") as fh:
                fh.write(blob)
            Wv = dequant_q8_0(np.frombuffer(blob, dtype=np.uint8), ne0, ne1)
            pb = float(np.linalg.norm(u @ W))
            pa = float(np.linalg.norm(u @ Wv))
            rel_l2 = float(np.linalg.norm(Wv - W) / max(np.linalg.norm(W), 1e-12))
            print("  %-40s %-7s rel_l2=%.4f proj_ret=%.4f" % (
                name, surf, rel_l2, pa / max(pb, 1e-12)), flush=True)
        else:
            ne0, ne1, ne2 = ne[0], ne[1], ne[2]
            data = np.frombuffer(t.data, dtype=np.uint8)
            row_bytes = (ne0 // QK) * 210
            exp_bytes = ne1 * row_bytes
            blobs, sse_num, sse_den, pb2, pa2 = [], 0.0, 0.0, 0.0, 0.0
            CH = 16
            for e0 in range(0, ne2, CH):
                e1 = min(e0 + CH, ne2)
                Wc = dequant_q6_k(data[e0 * exp_bytes:e1 * exp_bytes], ne0, ne1, e1 - e0)
                orig_c = np.linalg.norm(Wc.reshape(e1 - e0, -1), axis=1)
                proj_c = np.einsum("d,edk->ek", u, Wc)
                Ec = Wc - a.alpha * np.einsum("d,ek->edk", u, proj_c)
                new_c = np.linalg.norm(Ec.reshape(e1 - e0, -1), axis=1)
                Ec = Ec * (orig_c / np.clip(new_c, 1e-12, None))[:, None, None]
                blob_c = quantize_q6_k(Ec, ne0, ne1, e1 - e0)
                Vc = dequant_q6_k(np.frombuffer(blob_c, dtype=np.uint8), ne0, ne1, e1 - e0)
                sse_num += float(np.sum((Vc - Wc) ** 2))
                sse_den += float(np.sum(Wc ** 2))
                pb2 += float(np.sum(np.einsum("d,edk->ek", u, Wc) ** 2))
                pa2 += float(np.sum(np.einsum("d,edk->ek", u, Vc) ** 2))
                blobs.append(blob_c)
                del Wc, Ec, proj_c, Vc
            blob = b"".join(blobs)
            with open(cached, "wb") as fh:
                fh.write(blob)
            rel_l2 = float(np.sqrt(sse_num) / max(np.sqrt(sse_den), 1e-12))
            pb, pa = float(np.sqrt(pb2)), float(np.sqrt(pa2))
            print("  %-40s %-7s rel_l2=%.4f proj_ret=%.4f" % (
                name, surf, rel_l2, pa / max(pb, 1e-12)), flush=True)
        off = int(getattr(t, "data_offset", None) or t.field.offset)
        patches[name] = (off, blob, t)
        if pb is not None:
            receipt["targets"][name] = {
                "surface": surf, "layer": L,
                "rel_l2_change": round(rel_l2, 6),
                "proj_ret_ratio": round(pa / max(pb, 1e-12), 6),
            }

    if a.dry_run:
        print("DRY RUN: %d patches ready, no files written" % len(patches), flush=True)
        return

    out_dir = a.out_dir
    shard_out = os.path.join(out_dir, "UD-Q5_K_XL")
    os.makedirs(shard_out, exist_ok=True)
    new_s1 = os.path.join(shard_out, os.path.basename(s1))
    if not os.path.exists(new_s1):
        print("copying shard 1 (%.1f GB)..." % (os.path.getsize(s1) / 1e9), flush=True)
        shutil.copy2(s1, new_s1)
    with open(new_s1, "r+b") as fh:
        for name, (off, blob, t) in patches.items():
            fh.seek(off)
            cur = fh.read(len(blob))
            orig = np.frombuffer(t.data, dtype=np.uint8).tobytes()
            if cur != orig:
                raise SystemExit("offset mismatch on %s; aborting" % name)
        for i, (name, (off, blob, t)) in enumerate(patches.items()):
            fh.seek(off)
            fh.write(blob)
            if (i + 1) % 16 == 0:
                print("  patched %d/%d" % (i + 1, len(patches)), flush=True)

    worst = 0.0
    with open(new_s1, "rb") as fh:
        for (surf, L), name in sorted(targets.items()):
            off, blob, t = patches[name]
            fh.seek(off)
            cur = fh.read(len(blob))
            if cur != blob:
                raise SystemExit("post-write byte mismatch on %s" % name)
    ratios = [v["proj_ret_ratio"] for v in receipt["targets"].values()]
    if ratios:
        worst = max(ratios)
    print("verification: all 96 written regions byte-exact; "
          "worst bake proj_ret_ratio = %.6f (mean %.6f)" % (
              worst, sum(ratios) / len(ratios)), flush=True)

    for nm in sorted(os.listdir(a.src_dir)):
        sp = os.path.join(a.src_dir, nm)
        if os.path.isdir(sp):
            continue
        dp = os.path.join(out_dir, nm)
        if not os.path.exists(dp):
            shutil.copy2(sp, dp)
    dst2 = os.path.join(shard_out, os.path.basename(s2))
    if not os.path.exists(dst2):
        os.link(s2, dst2)

    with open(os.path.join(out_dir, "dwm-bake-receipt.json"), "w") as fh:
        json.dump(receipt, fh, indent=2)
    print("shard1 sha256: sha256:%s" % sha_file(new_s1), flush=True)
    print("DONE: %s" % new_s1, flush=True)


if __name__ == "__main__":
    main()
