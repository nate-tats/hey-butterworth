"""Parity test: does the ESP32 compute the same log-mel and probabilities as Python?

    python helpers/firmware_replay.py                         # 2 ww + 2 sp + 2 bg val clips
    python helpers/firmware_replay.py --wav a.wav b.wav --port /dev/cu.usbserial-0001

Needs firmware/butterworth_wake flashed and the Serial Monitor closed. For each clip:
  1. Send its int16 samples to the board ('P' command); the board runs its real front end and
     model on them instead of the mic and sends back every log-mel frame and every probability.
  2. Compute the same in Python:
       mel    features.logmel(int16 / 32768)                         (training front end)
       p      the int8 .tflite on the board's own frames   -> checks the TFLM model on the board
              the int8 .tflite on Python's frames          -> end to end
              the Keras model on Python's frames           -> the cost of int8
  3. Print the differences and PASS/FAIL.
A mel mismatch means a front-end bug (scaling, FFT, mel table); a probability mismatch on the
board's own frames means a model / quantization bug.
"""
import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np
import serial

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
from dataset_recording import BAUD, find_port, read_exact  # noqa: E402
from keras_to_tflite import DEFAULT_OUT, Int8Model  # noqa: E402

CHUNK = 256          # bytes per acked chunk; must match REPLAY_CHUNK in the firmware
MAX_SAMPLES = 3 * F.SR
MEL_TOL = 0.01       # 99th percentile |mel diff| on frames above the floor
FLOOR = np.log(1e-4)  # mel values below this are near-silence; float rounding dominates there
P_TOL = 0.02         # |p_board - p_tflite| on the board's own frames


def expect(ser, marker, timeout=10.0):
    """Read until marker; anything before it is board text (errors)."""
    seen = bytearray()
    deadline = time.time() + timeout
    while time.time() < deadline:
        b = ser.read(1)
        if b:
            seen += b
            if seen.endswith(marker):
                return
    text = seen[-300:].decode("ascii", errors="replace").strip() or "nothing"
    raise RuntimeError(f"timed out waiting for {marker!r}. Board said: {text!r}. "
                       "Is butterworth_wake flashed and the Serial Monitor closed?")


def replay(ser, samples):
    """Send int16 samples, return (mel (T, 40), probs (D,)) computed on the board."""
    n = len(samples)
    ser.reset_input_buffer()
    ser.write(b"P" + struct.pack("<I", n))
    expect(ser, b"RDY")
    data = samples.astype("<i2").tobytes()
    for off in range(0, len(data), CHUNK):
        ser.write(data[off:off + CHUNK])
        if read_exact(ser, 1, 5) != b"A":
            raise RuntimeError("bad ack from board")
    expect(ser, b"MEL", 30)
    T = struct.unpack("<I", read_exact(ser, 4, 5))[0]
    mel = np.frombuffer(read_exact(ser, T * F.N_MELS * 4, 60), "<f4").reshape(T, F.N_MELS)
    if read_exact(ser, 3, 30) != b"PRB":
        raise RuntimeError("expected PRB after the mel frames")
    D = struct.unpack("<I", read_exact(ser, 4, 5))[0]
    probs = np.frombuffer(read_exact(ser, D * 4, 5), "<f4")
    return mel, probs


def windows(mel):
    D = 1 + (len(mel) - F.N_FRAMES) // F.DECISION_HOP if len(mel) >= F.N_FRAMES else 0
    return np.stack([mel[F.DECISION_HOP * j:F.DECISION_HOP * j + F.N_FRAMES] for j in range(D)]) \
        if D else np.zeros((0, F.N_FRAMES, F.N_MELS), np.float32)


def default_clips(n_per_class, seed):
    rows = [r for r in F.split(F.read_manifest(F.default_manifest()))["val"] if Path(r["file"]).exists()]
    rng = np.random.default_rng(seed)
    out = []
    for cls in F.CLASSES:
        group = [r for r in rows if r["cls"] == cls]
        out += [Path(group[i]["file"]) for i in rng.choice(len(group), n_per_class, replace=False)]
    return out


def main():
    ap = argparse.ArgumentParser(description="Check the ESP32 front end and model against Python.")
    ap.add_argument("--wav", type=Path, nargs="+", help="clips to replay (default: random val clips)")
    ap.add_argument("--n", type=int, default=2, help="default clips per class (ww, sp, bg)")
    ap.add_argument("--tflite", type=Path, default=DEFAULT_OUT / "butterworth.tflite")
    ap.add_argument("--keras", type=Path, default=ROOT / "ml" / "best.keras",
                    help="also compare with Keras (skipped if the file is missing)")
    ap.add_argument("--port", help="serial port (default: auto)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    clips = args.wav or default_clips(args.n, args.seed)
    tfl = Int8Model(args.tflite.read_bytes())
    keras_model = None
    if args.keras and args.keras.exists():
        from tensorflow import keras
        keras_model = keras.models.load_model(args.keras, compile=False)

    port = find_port(args.port)
    ser = serial.Serial(port, BAUD, timeout=1)
    print(f"opened {port}; waiting for the board to boot ...")
    time.sleep(3)                 # opening the port resets the ESP32
    ser.reset_input_buffer()

    ok = True
    for path in clips:
        samples = F.to_int16(F.load_wav(path))[:MAX_SAMPLES]
        mel_dev, p_dev = replay(ser, samples)
        mel_py = F.logmel(F.to_float(samples))
        if mel_dev.shape != mel_py.shape:
            print(f"{path.name}: FAIL frame count board {mel_dev.shape} vs python {mel_py.shape}")
            ok = False
            continue
        d = np.abs(mel_dev - mel_py)
        loud = mel_py > FLOOR
        d99 = float(np.percentile(d[loud], 99)) if loud.any() else 0.0
        p_tfl_dev = tfl.predict(windows(mel_dev))
        p_tfl_py = tfl.predict(windows(mel_py))
        dp = float(np.abs(p_dev - p_tfl_dev).max()) if len(p_dev) else 0.0
        clip_ok = d99 < MEL_TOL and dp < P_TOL and len(p_dev) == len(p_tfl_dev)
        ok &= clip_ok

        print(f"\n{path.name}: {'PASS' if clip_ok else 'FAIL'}")
        print(f"  mel  {len(mel_py)} frames: |diff| 99th pct {d99:.2e} (tol {MEL_TOL}), "
              f"max {d.max():.2e}, mean {d.mean():.2e}")
        print(f"  p board          {np.array2string(p_dev, precision=3)}")
        print(f"  p tflite (board mel)  {np.array2string(p_tfl_dev, precision=3)}   max |diff| {dp:.3f} (tol {P_TOL})")
        print(f"  p tflite (python mel) {np.array2string(p_tfl_py, precision=3)}")
        if keras_model is not None and len(p_tfl_py):
            p_k = keras_model.predict(windows(mel_py), verbose=0)[:, 0]
            print(f"  p keras  (python mel) {np.array2string(p_k, precision=3)}")

    ser.close()
    print(f"\n{'ALL PASS' if ok else 'SOME FAILED'}: {len(clips)} clips")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
