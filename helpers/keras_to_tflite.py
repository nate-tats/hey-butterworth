"""Convert the trained Keras wake-word model to full-int8 TFLite for the ESP32.

    python helpers/keras_to_tflite.py                       # ml/best.keras -> firmware/butterworth_wake/
    python helpers/keras_to_tflite.py --model runs/<time>/best.keras

Steps:
  1. Load the Keras model (input "logmel" (1, 124, 40) float, output P(Butterworth) (1, 1)).
  2. Convert to TFLite with int8 weights, activations, input and output. The int8 ranges are
     calibrated on real, unaugmented val windows (features.eval_set), so the dataset must be
     on disk (dataset/processed/).
  3. Run the int8 model and the Keras model on the whole val set and print AUC, accuracy and
     error rates for both, so the cost of quantization is visible.
  4. Print the TFLite ops the model uses; the sketch's MicroMutableOpResolver must register
     exactly these.
  5. Write into --out:
       butterworth.tflite   the model (used by helpers/firmware_replay.py)
       model_data.h         the model as a C array + int8 input/output scale and zero point
       frontend_tables.h    Hann window and sparse mel filterbank, copied from ml/features.py
                            so the firmware's log-mel matches training exactly
Re-run after every retrain, then re-flash.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import features as F  # noqa: E402

DEFAULT_OUT = ROOT / "firmware" / "butterworth_wake"

# Ops registered in firmware/butterworth_wake/butterworth_wake.ino (keep in sync).
FIRMWARE_OPS = {"EXPAND_DIMS", "CONV_2D", "RESHAPE", "SQUEEZE", "FULLY_CONNECTED", "LOGISTIC"}


# ---------------------------------------------------------------- data
def val_windows(manifest, seed):
    """Fixed, unaugmented (N, 124, 40) val windows, labels and rows (as in train.py)."""
    man = F.read_manifest(manifest)
    store = F.AudioStore()
    F.annotate_spans(man, store)
    val = F.split(man)["val"]
    missing = [r for r in val if not Path(r["file"]).exists()]
    if missing:
        sessions = sorted({Path(r["path"]).stem.rsplit("_", 1)[0] for r in missing})
        print(f"WARNING: skipping {len(missing)} val clips not on disk ({', '.join(sessions)}); "
              f"download the latest dataset (dataset/README.md) to include them")
        val = [r for r in val if Path(r["file"]).exists()]
    print(f"building {len(val)} val windows from {manifest.name} ...")
    return F.eval_set(val, store, seed=seed)


def calibration_set(X, y, n, seed):
    """n windows, half wake / half not (or as close as the val set allows), shuffled."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = min(len(pos), n // 2)
    idx = np.concatenate([rng.choice(pos, k, replace=False),
                          rng.choice(neg, min(len(neg), n - k), replace=False)])
    rng.shuffle(idx)
    return X[idx]


# ---------------------------------------------------------------- conversion
def convert(model, calib):
    import tempfile

    import tensorflow as tf

    def representative():
        for x in calib:
            yield [x[None].astype(np.float32)]

    # Export to a SavedModel with a fixed batch of 1 and convert from that. Converting a Keras 3
    # model straight from a tf.function leaves its weights as variables (READ_VARIABLE fails).
    saved = tempfile.mkdtemp(prefix="butterworth_savedmodel_")
    model.export(saved, format="tf_saved_model", verbose=False,
                 input_signature=[tf.TensorSpec([1, F.N_FRAMES, F.N_MELS], tf.float32, name="logmel")])
    conv = tf.lite.TFLiteConverter.from_saved_model(saved)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


class Int8Model:
    """tf.lite.Interpreter wrapper: float log-mel window(s) in, float probability out."""

    def __init__(self, tflite_bytes):
        import tensorflow as tf
        # No XNNPACK delegate: it hides the real op names and the firmware doesn't use it.
        self.it = tf.lite.Interpreter(
            model_content=tflite_bytes,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.in_scale, self.in_zp = self.inp["quantization"]
        self.out_scale, self.out_zp = self.out["quantization"]
        assert self.inp["dtype"] == np.int8 and self.out["dtype"] == np.int8
        assert tuple(self.inp["shape"]) == (1, F.N_FRAMES, F.N_MELS), self.inp["shape"]
        assert tuple(self.out["shape"]) == (1, 1), self.out["shape"]

    def quantize(self, x):
        q = np.round(np.asarray(x, np.float32) / self.in_scale) + self.in_zp
        return np.clip(q, -128, 127).astype(np.int8)

    def predict(self, X):
        p = np.empty(len(X), np.float32)
        for i, x in enumerate(X):
            self.it.set_tensor(self.inp["index"], self.quantize(x)[None])
            self.it.invoke()
            q = self.it.get_tensor(self.out["index"])[0, 0]
            p[i] = (int(q) - self.out_zp) * self.out_scale
        return p

    def ops(self):
        return sorted({d["op_name"] for d in self.it._get_ops_details()})


# ---------------------------------------------------------------- metrics
def auc(p, y):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def summary(name, p, y, thr=0.5):
    fire = p >= thr
    fr = float((~fire[y == 1]).mean())
    fa = float(fire[y == 0].mean())
    acc = float((fire == (y == 1)).mean())
    a = auc(p, y)
    print(f"  {name:<8} AUC {a:.4f}   acc {acc:.4f}   false reject {fr:.4f}   false accept {fa:.4f}")
    return a


# ---------------------------------------------------------------- C headers
def c_bytes(data, per_line=12):
    lines = []
    for i in range(0, len(data), per_line):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + per_line]) + ",")
    return "\n".join(lines)


def c_floats(a, per_line=6):
    vals = [f"{float(v):.9g}f" for v in np.asarray(a, np.float32).ravel()]
    vals = [v if any(c in v for c in ".e") or "inf" in v or "nan" in v else v[:-1] + ".0f" for v in vals]
    return "\n".join("  " + ", ".join(vals[i:i + per_line]) + ","
                     for i in range(0, len(vals), per_line))


def c_ints(a, per_line=16):
    vals = [str(int(v)) for v in np.asarray(a).ravel()]
    return "\n".join("  " + ", ".join(vals[i:i + per_line]) + ","
                     for i in range(0, len(vals), per_line))


def model_header(tflite_bytes, m, src):
    return f"""// Generated by helpers/keras_to_tflite.py from {src} -- do not edit.
// Full-int8 TFLite model of the Butterworth wake-word CNN.
//   input  "logmel"        int8 (1, {F.N_FRAMES}, {F.N_MELS})   q = round(x / IN_SCALE) + IN_ZERO_POINT
//   output "p_butterworth" int8 (1, 1)          p = (q - OUT_ZERO_POINT) * OUT_SCALE
// Ops: {", ".join(m.ops())}
#pragma once
#include <stdint.h>

#define MODEL_IN_SCALE       {m.in_scale:.9g}f
#define MODEL_IN_ZERO_POINT  {m.in_zp}
#define MODEL_OUT_SCALE      {m.out_scale:.9g}f
#define MODEL_OUT_ZERO_POINT {m.out_zp}

const unsigned int g_model_len = {len(tflite_bytes)};
alignas(16) const unsigned char g_model[] = {{
{c_bytes(tflite_bytes)}
}};
"""


def frontend_header():
    mel = F.mel_matrix()                                    # (257, 40)
    starts, lens, offs, weights = [], [], [], []
    for m in range(F.N_MELS):
        nz = np.flatnonzero(mel[:, m] > 0)
        lo, hi = (int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, 0)
        starts.append(lo)
        lens.append(hi - lo)
        offs.append(len(weights))
        weights.extend(mel[lo:hi, m])
    hann = F._HANN
    return f"""// Generated by helpers/keras_to_tflite.py from ml/features.py -- do not edit.
// Front end tables, copied so the firmware's log-mel matches training exactly.
//   frame = last WIN samples * HANN, zero-padded to N_FFT
//   power[k] = |FFT(frame)[k]|^2, k = 0 .. N_FFT/2
//   mel[m] = sum_j MEL_W[MEL_OFF[m] + j] * power[MEL_START[m] + j], j < MEL_LEN[m]
//   logmel[m] = log(mel[m] + LOG_EPS)
#pragma once
#include <stdint.h>

#define FE_SR           {F.SR}
#define FE_WIN          {F.WIN}
#define FE_HOP          {F.HOP}
#define FE_N_FFT        {F.N_FFT}
#define FE_N_BINS       {F.N_FFT // 2 + 1}
#define FE_N_MELS       {F.N_MELS}
#define FE_LOG_EPS      {F.LOG_EPS:.9g}f
#define FE_N_FRAMES     {F.N_FRAMES}   // model window, frames
#define FE_DECISION_HOP {F.DECISION_HOP}    // frames between decisions
#define FE_MEL_N_WEIGHTS {len(weights)}

const float HANN[FE_WIN] = {{
{c_floats(hann)}
}};

const uint16_t MEL_START[FE_N_MELS] = {{
{c_ints(starts)}
}};
const uint16_t MEL_LEN[FE_N_MELS] = {{
{c_ints(lens)}
}};
const uint16_t MEL_OFF[FE_N_MELS] = {{
{c_ints(offs)}
}};
const float MEL_W[FE_MEL_N_WEIGHTS] = {{
{c_floats(weights)}
}};
"""


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Keras wake-word model -> int8 TFLite + C headers for the ESP32.")
    ap.add_argument("--model", type=Path, default=ROOT / "ml" / "best.keras")
    ap.add_argument("--manifest", type=Path, default=F.default_manifest())
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-calib", type=int, default=500, help="val windows used to calibrate int8 ranges")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from tensorflow import keras
    model = keras.models.load_model(args.model, compile=False)
    assert tuple(model.input_shape) == (None, F.N_FRAMES, F.N_MELS), model.input_shape
    print(f"loaded {args.model} ({model.count_params()} params)")

    X, y, _ = val_windows(args.manifest, args.seed)
    print(f"val: {len(X)} windows, {int(y.sum())} wake")
    calib = calibration_set(X, y, args.n_calib, args.seed)

    t = time.time()
    tfl = convert(model, calib)
    m = Int8Model(tfl)
    print(f"converted in {time.time() - t:.1f} s: {len(tfl) / 1024:.1f} KB, "
          f"input scale {m.in_scale:.6g} zp {m.in_zp}, output scale {m.out_scale:.6g} zp {m.out_zp}")
    lo, hi = (-128 - m.in_zp) * m.in_scale, (127 - m.in_zp) * m.in_scale
    print(f"  int8 input covers log-mel [{lo:.2f}, {hi:.2f}]; val windows span "
          f"[{X.min():.2f}, {X.max():.2f}]")

    ops = m.ops()
    print(f"ops: {', '.join(ops)}")
    missing = set(ops) - FIRMWARE_OPS
    if missing:
        print(f"  WARNING: firmware resolver does not register {sorted(missing)}; add them in "
              f"butterworth_wake.ino and here in FIRMWARE_OPS")

    print("val (threshold 0.5):")
    pk = model.predict(X, batch_size=512, verbose=0)[:, 0]
    pq = m.predict(X)
    a_k = summary("keras", pk, y)
    a_q = summary("int8", pq, y)
    d = np.abs(pk - pq)
    print(f"  |p_keras - p_int8|: mean {d.mean():.4f}, max {d.max():.4f}; "
          f"decisions that flip at 0.5: {int(((pk >= 0.5) != (pq >= 0.5)).sum())}")
    if a_k - a_q > 0.01:
        print(f"  WARNING: int8 loses {a_k - a_q:.4f} AUC; try more --n-calib windows")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "butterworth.tflite").write_bytes(tfl)
    try:
        src = args.model.resolve().relative_to(ROOT)
    except ValueError:
        src = args.model.name
    (args.out / "model_data.h").write_text(model_header(tfl, m, src))
    (args.out / "frontend_tables.h").write_text(frontend_header())
    print(f"wrote butterworth.tflite, model_data.h, frontend_tables.h -> {args.out}")


if __name__ == "__main__":
    main()
