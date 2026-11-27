# SchwanStems

A stem separator that lives inside your DAW. Drop a song on it and it splits the song into **vocals, drums, bass, guitar, piano and everything else**, then plays the stems back in time with the host on **eight separate stereo outputs**, or lets you drag them straight into tracks as audio files.

It is an instrument plugin (VST3 and AU) for **Apple Silicon Macs, macOS 14 or later**.

**Where it stands (v0.1):** six stems, from the open BS-RoFormer "SW" model. The plugin already has eight stem outputs; outputs 7 and 8 are waiting for a second model (see [What's next](#whats-next)). Separation is done once per song, in the background, not live on incoming audio.

## Getting the plugin

Every push to `main` runs the `Build` workflow on GitHub Actions. It compiles the plugin, runs the tests, and produces **`SchwanStems-<version>-macOS.pkg`**. Download it from the run's *Artifacts* section (`SchwanStems-macOS-installer`). Pushing a tag such as `v0.2.0` also publishes the installer as a GitHub Release.

The installer offers VST3, Audio Unit or both:

- `/Library/Audio/Plug-Ins/VST3/SchwanStems.vst3`
- `/Library/Audio/Plug-Ins/Components/SchwanStems.component`

The installer is not signed with an Apple Developer ID, so macOS will refuse to open it on a double-click. Right-click it and choose **Open**, or allow it under System Settings > Privacy & Security > *Open Anyway*. Then rescan plugins in Live (Settings > Plug-Ins > Rescan).

### The model

The plugin does not ship with the separation model. The first time you open it, it shows **Download model**: a one-time download of about 350 MB from Hugging Face into

    ~/Library/Application Support/SchwanStems/models/

The download is pinned to one revision of the file and checked against its SHA-256. After that the plugin never needs the network.

## Using it in Live

1. Put **SchwanStems** on a MIDI track.
2. Drop a song (WAV, AIFF, FLAC, MP3, M4A) anywhere on the plugin, or click **Open**.
3. Wait for the progress bar. The stems are cached, so the same song opens instantly next time and when you reopen the Live set.

Then there are two ways to get the stems into your set.

**Drag them out.** Each row has a grip on the right: drag it onto an audio track and Live gets that stem as an ordinary clip you can warp, chop and resample. **Drag all stems** drags every stem that has something in it at once. This is the route to take when the song has to follow your set's tempo.

**Play them from the plugin.** With **Follow host** on, the plugin plays the song in time with Live's transport. Switch on **Multi-out** and each stem leaves on its own output. On an audio track, set *Audio From* to the SchwanStems track and pick the output:

| Output | Stem |
| --- | --- |
| 1/2 | Mix (everything, while Multi-out is off) |
| 3/4 | Vocals |
| 5/6 | Drums |
| 7/8 | Bass |
| 9/10 | Guitar |
| 11/12 | Piano |
| 13/14 | Other |
| 15/16, 17/18 | reserved for stems 7 and 8 |

Each row also has mute, solo and a level, all automatable. **Play** auditions the stems while Live is stopped; click a waveform to move the playhead.

### Things to know

- The plugin plays the song at its own tempo, starting where **Starts at** says on the timeline (in seconds). It does not warp. Drag the stems out if you need that.
- "Other" also receives whatever the model left out, so the six stems always add back up to the original exactly.
- A stem with nothing in it (no piano in the song, say) is shown as *nothing found* and left out of **Drag all stems**.
- **Best** overlaps neighbouring chunks by half and takes about twice as long as **Fast** (a quarter). It applies to the next song you separate.
- **Core ML** is experimental: it asks Apple's Core ML to run the model on the GPU / Neural Engine. If it cannot start, the plugin falls back to the CPU.
- Stems are stored as 32-bit float WAVs at 44.1 kHz in `~/Library/Application Support/SchwanStems/cache/`, roughly 20 MB per stem per minute. **Show files** opens the folder; delete anything in there you no longer need.
- When Live runs at a rate other than 44.1 kHz the plugin converts on the fly with a simple interpolator. For the cleanest result at 48 or 96 kHz, drag the stems out and let Live do the conversion.
- Songs longer than 30 minutes are refused.

## The command-line tool

`schwanstems-cli` runs the same engine without the plugin, which is handy for comparing against Live's own stem separation:

```sh
schwanstems-cli song.wav out-folder                    # uses the model the plugin downloaded
schwanstems-cli song.wav out-folder --step 0.75        # Fast
schwanstems-cli song.wav out-folder --coreml
schwanstems-cli song.wav out-folder --model some.onnx
```

## How it works

```
 song ─► 44.1 kHz stereo ─► 4 s chunks ─► STFT ─► BS-RoFormer (ONNX Runtime) ─► inverse STFT ─┐
                                                                                             ▼
                 stems on disk ◄── leftover folded into "other" ◄── crossfade overlapping chunks
                       │
                       └─► memory-mapped ─► audio thread ─► mix bus + eight stem buses
```

- `src/engine/Stft.h` : the transform, matching `torch.stft` / `torch.istft`.
- `src/engine/Separator.cpp` : runs the network chunk by chunk and stitches the results.
- `src/engine/StemWorker.cpp` : file in, folder of stems out, on a background thread; the model download.
- `src/engine/StemSet.cpp` : opens a finished folder for playback.
- `src/engine/ModelSpec.cpp` : the model's address, checksum and settings. Any network with the same inputs and outputs (see the comment in `ModelSpec.h`) can be dropped in here.
- `src/PluginProcessor.cpp`, `src/PluginEditor.cpp` : the plugin itself.

### The model and its licence

The network is BS-RoFormer "SW" (six stems), trained by jarredou, in the ONNX conversion published as [`elicwhite/bs-roformer-sw-6stem-onnx`](https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx). The conversion code is MIT-licensed, but **the weights themselves carry no clear licence**, and another distributor labels them non-commercial. That is fine for personal use. Sort it out, or train or license a model, before selling anything built on this.

## Tests

The `Build` workflow runs three sets of checks on every push, using small stand-in networks made by `tests/make_test_model.py` (same inputs and outputs as the real one, but simple enough that the right answer is known):

- **Engine tests** (`tests/EngineTests.cpp`): the transform against a directly computed DFT, chunk stitching for several lengths and overlaps, exact-sum, stopping mid-run, resampling, and reading the stems back.
- **Plugin tests** (`tests/PluginTests.cpp`): drives the processor like a host and checks every bus: transport sync, Multi-out routing, mute / solo / level, start offset, the preview transport, 48 kHz hosts, and saving and restoring a session. Also writes a picture of the editor (`editor.png` in the run's `test-output` artifact).
- **Reference check** (`tests/run_reference_check.sh`): the C++ engine against an independent NumPy implementation of the whole pipeline.

The separate **Model check** workflow downloads the real model on a Mac runner, verifies the checksum, compares the engine with the Python reference on the real network, and prints how long an 8 second clip takes. It runs when `ModelSpec.cpp` or the ONNX Runtime version changes, or by hand from the Actions tab.

## Building locally

Needs CMake 3.22+ and Xcode. JUCE 8.0.9 is downloaded automatically. ONNX Runtime is fetched by a script from Microsoft's NuGet package, because its GitHub repository and release downloads went offline in November 2026.

```sh
scripts/fetch-onnxruntime.sh
cmake -S . -B build -G Xcode -DSCHWANSTEMS_COPY_AFTER_BUILD=ON
cmake --build build --config Release
```

`SCHWANSTEMS_COPY_AFTER_BUILD=ON` installs the plugins into your user plugin folders after each build. To build the installer from a local build:

```sh
scripts/make-pkg.sh build        # writes dist/SchwanStems-<version>-macOS.pkg
```

To sign it, set `CODESIGN_IDENTITY` and `INSTALLER_IDENTITY` (Developer ID Application / Installer).

The product name, manufacturer name and plugin codes are near the top of `CMakeLists.txt`.

## What's next

- **Stems 7 and 8.** The open [xlance-msr](https://github.com/ModistAndrew/xlance-msr) models (MIT) separate synths, orchestral instruments and percussion as their own classes. They are PyTorch checkpoints, so they need converting to the same ONNX layout first; the plan is to run them on the "other" stem and route the results to outputs 7 and 8.
- **A longer-context conversion of the main model.** The published ONNX file is fixed at 4 second chunks. The network was trained on longer ones, and converting it at its native length should improve quality at the cost of speed.
- **Speed.** Measure Core ML properly and make it the default if it holds up.
- **Capture from a track**, as an alternative to dropping a file.
