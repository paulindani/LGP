"""DESI DR1 BGS Bright photometric-redshift dataset from the NOIRLab Astro Data Lab (anonymous TAP, no account):
main-survey bright-program galaxies with the BGS_BRIGHT target bit, primary redshift, ZWARN = 0, DELTACHI2 > 40, SPECTYPE = GALAXY
(4.18M objects, z < 0.7), joined to their Legacy Survey DR9 photometry (desi_dr1.zpix x desi_dr1.photometry on TARGETID).

Features, the Happy / Teddy layout (one magnitude + four colours, Milky-Way-corrected AB magnitudes m = 22.5 - 2.5 log10(flux / mw_transmission)):
  values  [r, g - r, r - z, z - W1, W1 - W2]
  errors  [sd_r, sd(g - r), sd(r - z), sd(z - W1), sd(W1 - W2)]   with sd_m = 2.5 / ln 10 / (flux sqrt(ivar)), colour sds in quadrature
Rows with a non-positive flux or inverse variance in any band, or z <= 0, are dropped (reported); the error columns are clipped at their 99.9%
training quantiles (--clip_err_q; faint WISE fluxes give magnitude sds of 10-100). The split is the runners' rule (seed 0,
10% test, token 20-row val set), the value features are z-scored by the training rows and median-gap rescaled (tools/rescale_features_by_
median_gap.py), and the error columns are mapped with the same per-column factors. Outputs (datasets/):
  desi_bgs_test0.1_noval_raw5.npz, desi_bgs_test0.1_noval_raw5_mg.npz          the 5 value features (plain recipe)
  desi_bgs_test0.1_noval_raw10_mg_errcols.npz                                   [values | error sds] for --kernel_cols 5 / TabPFN with errors
  datasets/uci_data/desi_bgs/catalogue.npz                                      targetid, z, zerr, healpix, magnitudes, magnitude sds (the kept rows)
--n_max K keeps a random subset of K rows (seed 0) under the name desi_bgs<K/1000>k (e.g. desi_bgs1000k).

--from_catalogue rebuilds the split files from datasets/uci_data/desi_bgs/catalogue.npz (the kept rows) without the CSV / FITS sources;
--split_seed s > 0 draws the 90/10 split with seed s and adds _seed<s> to the file names; a comma list (0,1,2,3) writes every seed's
files from one read of the source. The paper's files come from --fits (the full zpix-main-bright.fits, tools/fetch_desi_fits.sh); the
Data Lab join loses the targets without a photometry-table row (4,184,842 instead of 4,384,166 rows after the selection).
Usage:  python tools/make_desi_bgs_dataset.py [--fits zpix-main-bright.fits | --csv_dir <dir with chunk_*.csv from the Data Lab query below>
                                              | --from_catalogue] [--n_max 0] [--split_seed 0]
The query (one chunk per k in 0..4, https://datalab.noirlab.edu/tap/sync, FORMAT=csv, MAXREC=2000000):
  SELECT z.targetid, z.z, z.zerr, z.deltachi2, z.healpix, p.flux_g, p.flux_r, p.flux_z, p.flux_w1, p.flux_w2, p.flux_ivar_g, p.flux_ivar_r,
         p.flux_ivar_z, p.flux_ivar_w1, p.flux_ivar_w2, p.mw_transmission_g, p.mw_transmission_r, p.mw_transmission_z, p.mw_transmission_w1,
         p.mw_transmission_w2, p.ebv, p.morphtype
  FROM desi_dr1.zpix AS z JOIN desi_dr1.photometry AS p ON z.targetid = p.targetid
  WHERE z.survey='main' AND z.program='bright' AND z.zcat_primary='true' AND z.zwarn=0 AND z.deltachi2>40 AND z.spectype='GALAXY'
        AND MOD(z.bgs_target, 4) >= 2 AND MOD(z.targetid, 5) = k
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
p = argparse.ArgumentParser()
p.add_argument("--csv_dir", default=os.path.join(_ROOT, "datasets", "uci_data", "desi_bgs"), help="directory with the chunk_*.csv files")
p.add_argument("--fits", default="", help="read the DESI zpix-main-bright.fits catalogue directly (data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/, 9.4 GB) "
               "instead of the Data Lab CSV chunks: same cuts, Milky Way transmission from EBV with the Legacy Survey coefficients")
p.add_argument("--from_catalogue", action="store_true", help="build the splits from datasets/uci_data/desi_bgs/catalogue.npz (magnitudes and sds of the kept rows)")
p.add_argument("--split_seed", default="0", help="seed(s) of the 90/10 split, comma-separated (0 = the runners' default split; s > 0 adds _seed<s>)")
p.add_argument("--n_max", type=int, default=0, help="> 0: random subset of this many rows (seed 0), dataset name desi_bgs<K/1000>k")
p.add_argument("--test_frac", type=float, default=0.1)
p.add_argument("--clip_err_q", type=float, default=0.999, help="clip every error column at this quantile of the training rows (faint WISE fluxes give magnitude sds of "
               "10-100; 0 = no clipping)")
args = p.parse_args()

BANDS = ["g", "r", "z", "w1", "w2"]
R_EXT = {"g": 3.214, "r": 2.165, "z": 1.211, "w1": 0.184, "w2": 0.113}                     # Legacy Surveys extinction coefficients (A_b / E(B-V))
if args.from_catalogue:                                                                   # the saved catalogue of the kept rows
    _c = np.load(os.path.join(_ROOT, "datasets", "uci_data", "desi_bgs", "catalogue.npz"))
    mag, sd, z, tid = np.asarray(_c["mag"], np.float64), np.asarray(_c["mag_sd"], np.float64), np.asarray(_c["z"], np.float64), _c["targetid"]
    cat = np.stack([np.asarray(_c[k], np.float64) for k in ("z", "zerr", "healpix", "ebv")], 1); ci = {"z": 0, "zerr": 1, "healpix": 2, "ebv": 3}
    print(f"catalogue.npz: {len(z)} kept rows", flush=True)
elif args.fits:                                                                           # the DESI catalogue file itself
    import fitsio
    h = fitsio.FITS(args.fits)[1]; nrows = h.get_nrows()
    print(f"{os.path.basename(args.fits)}: {nrows} rows", flush=True)
    names = h.get_colnames()
    sel_cols = ["TARGETID", "ZCAT_PRIMARY", "ZWARN", "DELTACHI2", "SPECTYPE", "BGS_TARGET"] + [c for c in ("SURVEY", "PROGRAM") if c in names]
    t = h.read(columns=sel_cols)
    keep0 = (t["ZCAT_PRIMARY"].astype(bool) & (t["ZWARN"] == 0) & (t["DELTACHI2"] > 40) & (np.char.strip(t["SPECTYPE"].astype(str)) == "GALAXY") & ((t["BGS_TARGET"] & 2) > 0))
    if "SURVEY" in names:                                                                 # zpix-main-bright.fits is main / bright by construction (no such columns)
        keep0 &= (np.char.strip(t["SURVEY"].astype(str)) == "main") & (np.char.strip(t["PROGRAM"].astype(str)) == "bright")
    rows = np.flatnonzero(keep0); print(f"selection (main / bright / primary / ZWARN 0 / DELTACHI2 > 40 / GALAXY / BGS_BRIGHT bit): {len(rows)} rows", flush=True)
    num_cols = ["targetid", "z", "zerr", "deltachi2", "healpix"] + [f"flux_{b}" for b in BANDS] + [f"flux_ivar_{b}" for b in BANDS] + [f"mw_transmission_{b}" for b in BANDS] + ["ebv"]
    d = h.read(rows=rows, columns=["TARGETID", "Z", "ZERR", "DELTACHI2", "HEALPIX", "EBV"] + [f"FLUX_{b.upper()}" for b in BANDS] + [f"FLUX_IVAR_{b.upper()}" for b in BANDS])
    ebv = d["EBV"].astype(np.float64); tid = d["TARGETID"].astype(np.int64)
    cat = np.stack([np.zeros(len(rows)), d["Z"], d["ZERR"], d["DELTACHI2"], d["HEALPIX"].astype(np.float64)]
                   + [d[f"FLUX_{b.upper()}"].astype(np.float64) for b in BANDS] + [d[f"FLUX_IVAR_{b.upper()}"].astype(np.float64) for b in BANDS]
                   + [10.0 ** (-0.4 * R_EXT[b] * ebv) for b in BANDS] + [ebv], axis=1)
    ci = {c: i for i, c in enumerate(num_cols)}
else:                                                                                     # the Astro Data Lab CSV chunks
    files = sorted(glob.glob(os.path.join(args.csv_dir, "chunk_*.csv")))
    assert files, f"no chunk_*.csv in {args.csv_dir}"
    cols = None; parts = []; tids = []
    for f in files:
        with open(f) as fh:
            header = fh.readline().strip().split(",")
        assert header[0] == "targetid" and "flux_g" in header, f"{f}: unexpected header {header[:5]}"
        cols = header
        parts.append(np.genfromtxt(f, delimiter=",", skip_header=1, dtype=np.float64, usecols=[i for i, c in enumerate(header) if c != "morphtype"]))
        tids.append(np.genfromtxt(f, delimiter=",", skip_header=1, dtype=np.int64, usecols=[0]))
        print(f"{os.path.basename(f)}: {parts[-1].shape[0]} rows", flush=True)
    num_cols = [c for c in cols if c != "morphtype"]
    cat = np.concatenate(parts, axis=0); tid = np.concatenate(tids); ci = {c: i for i, c in enumerate(num_cols)}
if not args.from_catalogue:                                                              # magnitudes and sds from the fluxes
    n0 = cat.shape[0]
    flux = np.stack([cat[:, ci[f"flux_{b}"]] for b in BANDS], 1); ivar = np.stack([cat[:, ci[f"flux_ivar_{b}"]] for b in BANDS], 1)
    mwt = np.stack([cat[:, ci[f"mw_transmission_{b}"]] for b in BANDS], 1)
    z = cat[:, ci["z"]]
    keep = np.all(flux > 0, axis=1) & np.all(ivar > 0, axis=1) & np.all(mwt > 0, axis=1) & (z > 0) & np.isfinite(cat).all(axis=1)
    print(f"kept {keep.sum()} of {n0} rows ({100 * (1 - keep.mean()):.2f}% dropped: non-positive flux / ivar in a band, z <= 0, non-finite); "
          f"per-band non-positive flux: {[(b, int((flux[:, i] <= 0).sum())) for i, b in enumerate(BANDS)]}", flush=True)
    cat, flux, ivar, mwt, z, tid = cat[keep], flux[keep], ivar[keep], mwt[keep], z[keep], tid[keep]
    mag = 22.5 - 2.5 * np.log10(flux / mwt)                                                  # Milky-Way-corrected AB magnitudes
    sd = 2.5 / np.log(10.0) / (flux * np.sqrt(ivar))                                          # magnitude sds (the extinction correction is a constant shift)
g, r, zz, w1, w2 = (mag[:, i] for i in range(5)); sg, sr, sz, sw1, sw2 = (sd[:, i] for i in range(5))
V = np.stack([r, g - r, r - zz, zz - w1, w1 - w2], 1)
E = np.stack([sr, np.hypot(sg, sr), np.hypot(sr, sz), np.hypot(sz, sw1), np.hypot(sw1, sw2)], 1)
name = "desi_bgs"
if args.n_max and args.n_max < len(z):
    sub = np.random.RandomState(0).choice(len(z), args.n_max, replace=False); sub.sort()
    cat, V, E, z, mag, sd, tid = cat[sub], V[sub], E[sub], z[sub], mag[sub], sd[sub], tid[sub]
    name = f"desi_bgs{args.n_max // 1000}k"
d_ = os.path.join(_ROOT, "datasets", "uci_data", "desi_bgs"); os.makedirs(d_, exist_ok=True)
if not args.n_max and not args.from_catalogue:
    np.savez(os.path.join(d_, "catalogue.npz"), targetid=tid, z=z, zerr=cat[:, ci["zerr"]], healpix=cat[:, ci["healpix"]].astype(np.int64),
             mag=mag.astype(np.float32), mag_sd=sd.astype(np.float32), ebv=cat[:, ci["ebv"]].astype(np.float32), bands=np.asarray(BANDS))
for seed in [int(v) for v in str(args.split_seed).split(",")]:                          # one split file set per seed (one read of the source)
    n = len(z); rs = np.random.RandomState(seed); perm = rs.permutation(n); n_te = int(round(args.test_frac * n))   # the make_raw_npz.py split rule
    te, rest = perm[:n_te], perm[n_te:]; va, tr = rest[:20], rest[20:]
    mu, s0 = V[tr].mean(0), V[tr].std(0) + 1e-12
    Xs = (V - mu) / s0; Es = E / s0                                                            # z-scored values; sds in the same units
    sfx = f"_test{args.test_frac:g}_noval" + (f"_seed{seed}" if seed else "")
    raw5 = os.path.join(_ROOT, "datasets", f"{name}{sfx}_raw5.npz"); mg5 = raw5.replace(".npz", "_mg.npz")
    np.savez(raw5, X_tr=Xs[tr], y_tr=z[tr], X_va=Xs[va], y_va=z[va], X_te=Xs[te], y_te=z[te])
    subprocess.run([sys.executable, os.path.join(_HERE, "rescale_features_by_median_gap.py"), raw5, mg5], check=True)
    m = np.load(mg5); ratio = np.median(m["X_tr"] / np.where(np.abs(Xs[tr]) > 1e-9, Xs[tr], np.nan), axis=0)   # the per-column median-gap factors
    assert np.allclose(m["X_tr"], Xs[tr] * ratio, atol=1e-5), "median-gap rescaling is not a per-column scaling?"
    Em = Es * ratio                                                                             # error sds under the same linear map
    if args.clip_err_q > 0:                                                                     # clip the error columns at a high training quantile (WISE non-detections)
        cap = np.quantile(Em[tr], args.clip_err_q, axis=0); n_clip = int((Em[tr] > cap).any(axis=1).sum())
        print(f"error columns clipped at their {100 * args.clip_err_q:g}% training quantiles {np.round(cap, 3).tolist()} ({n_clip} training rows affected; "
              f"unclipped maxima {np.round(Em[tr].max(0), 1).tolist()})", flush=True)
        Em = np.minimum(Em, cap)
    out = os.path.join(_ROOT, "datasets", f"{name}{sfx}_raw10_mg_errcols.npz")
    np.savez(out, X_tr=np.concatenate([m["X_tr"], Em[tr]], 1), y_tr=z[tr], X_va=np.concatenate([m["X_va"], Em[va]], 1), y_va=z[va],
             X_te=np.concatenate([m["X_te"], Em[te]], 1), y_te=z[te])
    print(f"{name}: {n} rows, train {len(tr)} / val {len(va)} / test {len(te)}; z mean {z.mean():.4f} sd {z.std():.4f} quantiles 1/50/99% {np.quantile(z, [0.01, 0.5, 0.99]).round(4).tolist()}; "
          f"r range [{r.min():.2f}, {r.max():.2f}]; median error sd / feature sd per column {np.round(np.median(Es[tr], 0), 3).tolist()}, 90% {np.round(np.quantile(Es[tr], 0.9, axis=0), 3).tolist()}; "
          f"median-gap factors {np.round(ratio, 3).tolist()} -> {os.path.basename(raw5)}, {os.path.basename(mg5)}, {os.path.basename(out)}", flush=True)
