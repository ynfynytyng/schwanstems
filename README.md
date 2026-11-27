# SchwanStems

A stem separator that lives inside your DAW. Drop a song on it and it splits the song into **vocals, drums, bass, guitar, piano, synth, orchestral and everything else**, then plays the stems back in time with the host on **eight separate stereo outputs**, or lets you drag them straight into tracks as audio files.

It is an instrument plugin (VST3 and AU) for **Apple Silicon Macs, macOS 14 or later**.

**Where it stands (v0.2):**

- Six stems (vocals, drums, bass, guitar, piano, other) work out of the box, from the open BS-RoFormer "SW" model.
- Synth and orchestral are added by two more models that you install once (see [More model files](#more-model-files)).
- It is slow: separation runs on the CPU unless a speed test has shown Core ML to be faster on your Mac (see [Speed](#speed)). Expect many minutes per song.
- Separation is done once per song, in the background, not live on incoming audio.

## Getting the plugin

Every push to `main` runs the `Build` workflow on GitHub Actions. It compiles the plugin, runs the tests, and produces **`SchwanStems-<version>-macOS.pkg`**. Download it from the run's *Artifacts* section (`SchwanStems-macOS-installer`). Pushing a tag such as `v0.3.0` also publishes the installer as a GitHub Release.

The installer offers VST3, Audio Unit or both:

- `/Library/Audio/Plug-Ins/VST3/SchwanStems.vst3`
- `/Library/Audio/Plug-Ins/Components/SchwanStems.component`

The installer is not signed with an Apple Developer ID, so macOS will refuse to open it on a double-click. Right-click it and choose **Open**, or allow it under System Settings > Privacy & Security > *Open Anyway*. Then rescan plugins in Live (Settings > Plug-Ins > Rescan).

### The main model

The plugin does not ship with the separation model. The first time you open it, it shows **Download model**: a one-time download of about 350 MB from Hugging Face into

    ~/Library/Application Support/SchwanStems/models/

The download is pinned to one revision of the file and checked against its SHA-256. After that the plugin never needs the network. Keep a copy of the file: the account that first hosted these weights has already disappeared from Hugging Face once.

### More model files

This repository's **Releases** page has a release called **Model files** (`models-v1`) with three more files. Download the ones you want and drop them on the plugin window; it copies them into the models folder.

| File | Size | What it adds |
| --- | --- | --- |
| `schwanstems_synth.onnx` | 212 MB | the synth stem |
| `schwanstems_orchestral.onnx` | 212 MB | the orchestral stem |
| `schwanstems_six_stems.onnx` | about 700 MB | the same six-stem model as the main download, in a form Core ML can run (see [Speed](#speed)). Used instead of the main download when it is installed. |

With either of the first two installed, the **Extra stems** switch becomes available.

All three are produced by this repository's `Models` workflow (see [The models and their licences](#the-models-and-their-licences)).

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
| 15/16 | Synth (with the extra stems) |
| 17/18 | Orchestral (with the extra stems) |

Each row also has mute, solo and a level, all automatable. **Play** auditions the stems while Live is stopped; click a waveform to move the playhead.

### Extra stems: how they behave

With **Extra stems** on, the plugin first makes the six stems, then runs the synth model and the orchestral model on what is left in *Other*. Each new stem is taken out of *Other*, so the eight stems still add back up to the original exactly.

- It takes roughly **three times as long** as six stems: each extra model is as much work as the main one.
- The six-stem result is kept in its own cache folder. If you separate a song with six stems first and add the extra stems later, only the two extra models run. If you cancel while the extra stems are being made, you get the finished six.
- The switch applies to the next song you separate.

### Things to know

- The plugin plays the song at its own tempo, starting where **Starts at** says on the timeline (in seconds). It does not warp. Drag the stems out if you need that.
- A stem with nothing in it (no piano in the song, say) is shown as *nothing found* and left out of **Drag all stems**.
- **Best** overlaps neighbouring chunks by half and takes about twice as long as **Fast** (a quarter). It applies to the next song you separate.
- Stems are stored as 32-bit float WAVs at 44.1 kHz in `~/Library/Application Support/SchwanStems/cache/`, roughly 20 MB per stem per minute. **Show files** opens the folder; delete anything in there you no longer need.
- When Live runs at a rate other than 44.1 kHz the plugin converts on the fly with a simple interpolator. For the cleanest result at 48 or 96 kHz, drag the stems out and let Live do the conversion.
- Songs longer than 30 minutes are refused.
- Separating uses a lot of memory while it runs: about 6 GB at its peak in testing.

## Speed

The models are large, and on the CPU they are slow. The only measurements so far are from GitHub's hosted Mac runner (a small virtual machine: two threads, 7 GB of memory, no real GPU): about 40 seconds per 4-second chunk for the six-stem model, and about 17 seconds per 5-second chunk for one of the extra-stem models. A real Mac will be several times faster, but a song still takes minutes, and eight stems three times as long as six. Passages that are silent are skipped.

**Compute** chooses what runs the models:

- **CPU**: always works.
- **Core ML**: Apple's framework, which can use the GPU. Potentially much faster, but **not yet tried on a real Mac**. Loading a model into Core ML for the first time can take minutes and cannot be cancelled.
- **Auto** (the default): Core ML for the models where the speed test found it faster and just as accurate, the CPU otherwise. Until you have run the speed test, that means the CPU.

Core ML needs the model in a shape it can take whole. The files in the `models-v1` release are made that way. On the hosted Mac runner, with a full-size network converted the same way (random weights), Core ML took it as a single piece (2,755 of its 2,757 operations), loaded it in about a minute and a half, matched the CPU's output to 121 dB, and ran a chunk in 12.5 seconds against the CPU's 16.8, without a real GPU to help. The six-stem file the plugin downloads by itself is different: Core ML splits it into 174 pieces and did not finish loading it in 25 minutes on that runner. So **for Core ML, install `schwanstems_six_stems.onnx`** from the release.

### The speed test

Run this once in Terminal, with Live closed:

```sh
"/Library/Audio/Plug-Ins/VST3/SchwanStems.vst3/Contents/Helpers/schwanstems-cli" --benchmark
```

For each installed model it times one chunk on the CPU, then on Core ML, and checks that Core ML's output matches the CPU's. Core ML is only adopted if it agrees to 40 dB or better and is clearly faster. The result is saved in `~/Library/Application Support/SchwanStems/backend.json`, and **Auto** follows it from then on.

- It gives up after 20 minutes (`--timeout <seconds>` changes that). The CPU timing is written down before Core ML is tried, so a Core ML that hangs, or that you stop with Ctrl-C, simply leaves that model on the CPU.
- Core ML keeps its compiled copy of each model in `~/Library/Application Support/SchwanStems/coreml-cache/`, so later loads are quicker.
- `--coreml-units ALL` lets Core ML use the Neural Engine as well as the GPU (the default is `CPUAndGPU`).
- Delete `backend.json` to forget the results.

## The command-line tool

`schwanstems-cli` runs the same engine without the plugin, which is handy for comparing against Live's own stem separation. It is inside the plugin bundle (`Contents/Helpers/`) and uses the models the plugin installed.

```sh
schwanstems-cli song.wav out-folder                    # six stems
schwanstems-cli song.wav out-folder --extras           # plus synth and orchestral
schwanstems-cli song.wav out-folder --step 0.75        # Fast
schwanstems-cli song.wav out-folder --compute coreml   # cpu | coreml | auto
schwanstems-cli --benchmark                            # the speed test
```

## How it works

```
 song ─► 44.1 kHz stereo ─► 4 s chunks ─► STFT ─► BS-RoFormer (ONNX Runtime) ─► inverse STFT ─┐
                                                                                             ▼
        six stems on disk ◄── leftover folded into "other" ◄── crossfade overlapping chunks
               │
               ├─► "other" ─► 48 kHz ─► synth model ─► synth stem, taken out of "other"
               │                 └────► orchestral model ─► orchestral stem, taken out of "other"
               ▼
     memory-mapped stems ─► audio thread ─► mix bus + eight stem buses
```

- `src/engine/Stft.h` : the transform, matching `torch.stft` / `torch.istft`.
- `src/engine/Separator.cpp` : runs one network chunk by chunk and stitches the results.
- `src/engine/Separation.cpp` : file in, folder of stems out: the six-stem pass, the extra models, and the CPU / Core ML choice.
- `src/engine/StemWorker.cpp` : the plugin's background thread, the model download, and installing dropped model files.
- `src/engine/StemSet.cpp` : opens a finished folder for playback.
- `src/engine/ModelSpec.cpp` : each model's file, address, checksum and settings.
- `src/PluginProcessor.cpp`, `src/PluginEditor.cpp` : the plugin itself.
- `tools/bsroformer.py`, `tools/export_model.py` : the network and its conversion to ONNX (see below).

### The models and their licences

**Six stems.** BS-RoFormer "SW", in the ONNX conversion published as [`elicwhite/bs-roformer-sw-6stem-onnx`](https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx). The conversion code is MIT-licensed, but **the weights themselves carry no clear licence**, and the account that first hosted them is gone.

**Synth and orchestral.** `syn_mss1.pth` and `orch_mss1.pth` from the [X-LANCE Music Source Restoration system](https://github.com/ModistAndrew/xlance-msr) (MIT). They are the same kind of network as the six-stem model, trained at 48 kHz to pull one instrument family out of the six-stem model's *Other*, which is exactly how they are used here. Their authors trained them on MoisesDB and RawStems; MoisesDB is a non-commercial research dataset.

All of this is fine for personal use. Sort out the licensing, or train or license models, before selling anything built on this.

**How the release files are converted.** Nothing from the original code bases is run. `tools/bsroformer.py` is this project's own write-up of the network, and only the weights are read from the checkpoints. The `Models` workflow proves the write-up is right before using it: loaded with the six-stem checkpoint, it reproduces the published six-stem ONNX file (which was converted from the original implementation) to about 128 dB. `schwanstems_six_stems.onnx` is that same checkpoint converted this way, and the workflow also checks that its stems match the published file's.

## Tests

The `Build` workflow runs three sets of checks on every push, using small stand-in networks made by `tests/make_test_model.py` (same inputs and outputs as the real ones, but simple enough that the right answer is known):

- **Engine tests** (`tests/EngineTests.cpp`): the transform against a directly computed DFT, chunk stitching for several lengths and overlaps, exact-sum, stopping mid-run, silent chunks, resampling, reading the stems back, the extra-stem pipeline (including a model at another sample rate, and reuse of a finished six-stem result), and the CPU / Core ML choice.
- **Plugin tests** (`tests/PluginTests.cpp`): drives the processor like a host and checks every bus: transport sync, Multi-out routing, mute / solo / level, start offset, the preview transport, 48 kHz hosts, saving and restoring a session, installing dropped model files, and extra stems on their own outputs. Also writes a picture of the editor (`editor.png` in the run's `test-output` artifact).
- **Reference check** (`tests/run_reference_check.sh`): the C++ engine against an independent NumPy implementation of the whole pipeline.

Two more workflows deal with the real models. Both can be run by hand from the Actions tab.

- **Models** (Linux, runs when the conversion code changes): checks `tools/bsroformer.py` against the published six-stem file, converts the six-stem, synth and orchestral checkpoints, checks each converted file against PyTorch and through the C++ engine, runs all three together on a clip (eight stems that add up to the input), and publishes the files as the `models-v1` release.
- **Model check** (Mac, by hand only: about 20 minutes of runner time): downloads the published six-stem model, verifies its checksum, and compares the C++ engine with the Python reference on it. It also checks Core ML on a small network of the same structure, and tries Core ML with a time limit on a full-size network and on the published file.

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

To convert a model yourself (Python with `torch onnx onnxruntime numpy`):

```sh
python3 tools/export_model.py --checkpoint syn_mss1.pth --stems synth \
    --sample-rate 48000 --chunk-samples 240000 --output schwanstems_synth.onnx
```

## What's next

- **Core ML numbers from a real Mac.** Everything about Core ML here is untested on real hardware. The speed test above is how to find out; its output decides whether Core ML becomes the default.
- **A longer-context conversion of the six-stem model.** Both six-stem files work on 4 second chunks. The same network can be converted at a longer chunk length with `tools/export_model.py`, which should improve quality at the cost of speed and memory.
- **A speed-test button in the plugin**, running the command-line tool in the background.
- **Capture from a track**, as an alternative to dropping a file.
