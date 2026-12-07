# firmware

| Sketch | What it does |
|---|---|
| `audio_recording_test/` | Records clips from the I2S MEMS mic and sends them over serial (used by `helpers/dataset_recording.py`) |
| `butterworth_wake/` | **Wake-word detector**: mic → log-mel → int8 CNN (TFLite Micro) → LED + Serial on "hey Butterworth" |
| `audio_test.py` | Serial test script for the recording sketch |

## butterworth_wake

### What the model takes and gives

| | Shape | Type | Meaning |
|---|---|---|---|
| Input `logmel` | (1, 124, 40) | int8 (quantized log-mel) | 124 frames × 40 mel bins = the last 1.26 s of audio |
| Output `p_butterworth` | (1, 1) | int8 → float | P("hey Butterworth"), 0–1 |

The int8 input is `q = round(logmel / scale) + zero_point`, and the output is `p = (q − zero_point) × scale`. The firmware
reads the scale and zero point from the model at startup.

### What the firmware computes (identical to `ml/features.py` `logmel()`)

1. **Mic sample** (16 kHz): the 32-bit I2S word, shifted `>> 16` to int16, then `/ 32768` to a float in [−1, 1).
   The MEMS training clips were captured the same way (`audio_recording_test`).
2. **Every 160 new samples (10 ms)** one log-mel frame is computed from the last 480 samples (30 ms):
   1. Multiply by a periodic Hann window and zero-pad to 512.
   2. Run a 512-point FFT (esp-dsp) and take the power |X|² of bins 0–256.
   3. Apply 40 HTK mel filters (125–7500 Hz, DC bin dropped).
   4. Take `log(x + 1e-6)`. There is no other normalization.

   The Hann window and mel filters are not recomputed in C. They come from `frontend_tables.h`, which is
   generated from `features.py`.
3. **Every 24 new frames (240 ms)**, once 124 frames exist, the last 124 frames are quantized to int8 and the
   CNN runs. Decision *j* sees frames `[24j, 24j + 124)`, the same windows as `StreamingButterworth` in `ml/train.py`.
4. **Detection:** when `p ≥ threshold` (0.5 by default; set it with `T` over Serial), the LED on GPIO2 lights for 300 ms and `WAKE p=0.93` is printed.
   A 1 s cooldown stops one utterance from firing twice.

Audio capture runs in its own FreeRTOS task on core 0, feeding a ~0.5 s ring buffer. The front end and the model run in
`loop()` on core 1, so the mic is never starved while the model runs.

### Step by step

**1. Convert the model** (needs TensorFlow and the dataset in `dataset/processed/` for calibration):

```
python helpers/keras_to_tflite.py                                # ml/best.keras
python helpers/keras_to_tflite.py --model runs/<time>/best.keras # or a specific run
```

This writes `butterworth.tflite`, `model_data.h` and `frontend_tables.h` into `firmware/butterworth_wake/` and prints:
- **AUC / accuracy / false reject / false accept**, Keras vs int8. Int8 should be within ~0.01 AUC of Keras.
- **ops**: every op it prints must be registered in `setupModel()` in the sketch. The script warns if one is missing.

Re-run this after every retrain, then re-flash.

**2. Arduino IDE setup** (one time)
- Boards Manager: **esp32 by Espressif Systems, 3.x** (tested with 3.3.12). TFLite Micro, esp-nn and esp-dsp come
  with it. Do **not** install a separate TensorFlow Lite library; it would clash.
- Board: **ESP32 Dev Module**. The partition scheme can stay at the default: the model is ~80 KB.

**3. Flash**
- Open `firmware/butterworth_wake/butterworth_wake.ino`, select the port, and Upload.
- Or with arduino-cli: `arduino-cli compile --upload -p <port> firmware/butterworth_wake` (the FQBN comes from `sketch.yaml`).

**4. Check the startup log** (Serial Monitor, 115200):

```
Model: 70xxx bytes, arena used 2xxxx of 40960 bytes
  input int8 (1, 124, 40) scale 0.0xxx zp xx; output scale 0.00390625 zp -128
Listening for "hey Butterworth" (threshold 0.50). ...
```

A fast-blinking LED means setup failed; the line before it says why.

**5. Parity test** (close the Serial Monitor first, since the script needs the port):

```
python helpers/firmware_replay.py
```

It sends real val clips to the board in place of the mic and compares the board's log-mel frames and probabilities
with Python's. Every clip should PASS. Do this before judging accuracy by ear.

**6. Try it and tune**
- Say "hey Butterworth" → LED + `WAKE p=…`.
- Send `d` in the Serial Monitor to print every probability (4 per second). Watch what background speech and noise
  score, then send e.g. `T0.7` to set the threshold. It is saved in flash and survives reboots and re-opening the
  Serial Monitor; re-flashing keeps it too.
- Send `s` to stop all printing, `w` to get the `WAKE` lines back.
- Send `t` for timing: inference must stay far below 240000 µs, and audio overruns should stay 0.

### Serial commands

Type in the Serial Monitor (115200 baud) and press Enter.

| Command | What it does |
|---|---|
| `T0.7` | Set the detection threshold (between 0 and 1), saved in flash |
| `d` | Print every probability, 4 per second |
| `s` | Stop all printing (probabilities and `WAKE` lines); the LED still lights |
| `w` | Print `WAKE` lines again |
| `t` | Threshold, print settings, timing, memory, audio overruns |
| `h` | List the commands |
| `P` | Replay test; used by `helpers/firmware_replay.py`, not typed by hand |

### Settings (top of the sketch)

| Constant | Default | |
|---|---|---|
| `DEFAULT_THRESHOLD` | 0.5 | Threshold used until one is set with `T` |
| `COOLDOWN_MS` | 1000 | Minimum time between detections |
| `LED_ON_MS` | 300 | LED on-time per detection |
| `ARENA_SIZE` | 40 KB | TFLM working memory, allocated from the heap; startup prints how much is used |
| `PIN_*` | 25 / 26 / 4 / 2 | BCLK / WS / DIN / LED, same as `audio_recording_test` |

### Troubleshooting

| Symptom | Fix |
|---|---|
| `Didn't find op for builtin opcode …` / `AllocateTensors failed` | Add the op to the resolver in `setupModel()` (and to `FIRMWARE_OPS` in `keras_to_tflite.py`); or raise `ARENA_SIZE` |
| Compile errors about duplicate TFLite symbols | Remove other TensorFlow Lite libraries from `~/Documents/Arduino/libraries` |
| `firmware_replay.py` mel FAIL | Front-end bug: check the `>> 16` / `/ 32768` scaling and that `frontend_tables.h` was regenerated |
| `firmware_replay.py` p FAIL (board mel OK) | Model mismatch: the `.tflite` next to the sketch is not the one flashed. Re-run the converter and re-flash |
| p stuck near a constant | Mic not delivering audio: check wiring and the I2S slot (`I2S_STD_SLOT_RIGHT`); compare with `audio_recording_test` `t` |
| Audio overruns in `t` | `loop()` is too slow: check inference time; remove other work from `loop()` |
| Many false wakes | Raise the threshold (`T0.7`); next step is the false-accepts-per-hour threshold choice in `Butterworth.md` section 7 |
