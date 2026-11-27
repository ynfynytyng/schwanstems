// Offline checks for the separation engine. Run in CI on every push.
//
//   schwanstems_tests <gains-model.onnx> <scratch folder>
//
// The model is the stand-in built by tests/make_test_model.py --mode gains (3 stems, fft 512,
// hop 128, chunk 16384). Its stems are the input times 0.5, 0.3 and 0.1.
//
//   schwanstems_tests <gains-model.onnx> <scratch folder> <one-stem-gains-model.onnx>
//
// With the third argument (make_test_model.py --mode gains --stems 1: one stem, half the input)
// the extra-stem pipeline is tested as well.

#include "../src/engine/Stft.h"
#include "../src/engine/StemWorker.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <cstdlib>
#include <iostream>

namespace
{
int failures = 0;

void check (bool ok, const juce::String& what)
{
    std::cout << (ok ? "  ok    " : "  FAIL  ") << what << std::endl;
    if (! ok)
        ++failures;
}

std::vector<float> noise (int length, int seed)
{
    juce::Random random (seed);
    std::vector<float> x ((size_t) length);
    for (auto& v : x)
        v = random.nextFloat() * 2.0f - 1.0f;
    return x;
}

void testStft()
{
    std::cout << "STFT" << std::endl;

    const int fftSize = 512, hop = 128, length = 16384, frames = 1 + length / hop, bins = fftSize / 2 + 1;
    const auto x = noise (length, 1);

    schwan::Stft stft (fftSize, hop, frames);
    std::vector<float> re ((size_t) bins * (size_t) frames), im (re.size());
    stft.forward (x.data(), length, re.data(), im.data());

    // Compare a spread of bins and frames (including both edges) with a directly computed DFT.
    double worst = 0.0;
    for (int t : { 0, 1, 2, 64, frames - 2, frames - 1 })
        for (int f : { 0, 1, 7, 100, bins - 2, bins - 1 })
        {
            double sumRe = 0.0, sumIm = 0.0;
            for (int n = 0; n < fftSize; ++n)
            {
                int i = t * hop - fftSize / 2 + n;
                if (i < 0)             i = -i;
                else if (i >= length)  i = 2 * (length - 1) - i;

                const double w = 0.5 - 0.5 * std::cos (2.0 * juce::MathConstants<double>::pi * n / fftSize);
                const double phase = -2.0 * juce::MathConstants<double>::pi * f * n / fftSize;
                sumRe += x[(size_t) i] * w * std::cos (phase);
                sumIm += x[(size_t) i] * w * std::sin (phase);
            }

            worst = juce::jmax (worst, std::abs (sumRe - re[(size_t) f * (size_t) frames + (size_t) t]),
                                       std::abs (sumIm - im[(size_t) f * (size_t) frames + (size_t) t]));
        }

    check (worst < 2.0e-3, "forward transform matches a direct DFT (worst error " + juce::String (worst, 6) + ")");

    std::vector<float> y ((size_t) stft.inverseLength());
    stft.inverse (re.data(), im.data(), y.data());

    double roundTrip = 0.0;
    for (int n = 0; n < stft.inverseLength(); ++n)
        roundTrip = juce::jmax (roundTrip, (double) std::abs (y[(size_t) n] - x[(size_t) n]));

    check (stft.inverseLength() == hop * (frames - 1), "inverse length");
    check (roundTrip < 1.0e-4, "forward then inverse returns the input (worst error " + juce::String (roundTrip, 7) + ")");
}

schwan::ModelSpec testSpec()
{
    schwan::ModelSpec spec;
    spec.id = "test-gains";
    spec.fftSize = 512;
    spec.hop = 128;
    spec.chunkSamples = 16384;
    spec.sampleRate = 44100.0;
    spec.stems = { "bass", "other", "vocals" };     // gains 0.5, 0.3, 0.1
    return spec;
}

schwan::Pipeline testPipeline (const juce::File& modelFile)
{
    schwan::Pipeline pipeline;
    pipeline.base = testSpec();
    pipeline.base.fileOverride = modelFile;
    return pipeline;
}

/** The numeric checks compare against exact answers, so they always run on the CPU. */
schwan::SeparationSettings cpuOnly()
{
    schwan::SeparationSettings settings;
    settings.compute = schwan::Compute::cpu;
    settings.numThreads = 1;
    return settings;
}

void writeWav (const juce::File& file, const juce::AudioBuffer<float>& buffer, double rate)
{
    file.deleteFile();
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> stream = file.createOutputStream();
    auto writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions()
                                                   .withSampleRate (rate).withNumChannels (buffer.getNumChannels()).withBitsPerSample (32)
                                                   .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint));
    writer->writeFromAudioSampleBuffer (buffer, 0, buffer.getNumSamples());
}

void testSeparator (const juce::File& modelFile, double stepFraction, int length)
{
    std::cout << "Separator, step " << stepFraction << ", " << length << " samples" << std::endl;

    juce::AudioBuffer<float> mix (2, length);
    for (int ch = 0; ch < 2; ++ch)
    {
        const auto x = noise (length, 10 + ch);
        mix.copyFrom (ch, 0, x.data(), length);
    }

    const auto spec = testSpec();
    const float gains[] = { 0.5f, 0.3f, 0.1f };

    for (bool exactSum : { false, true })
    {
        schwan::Separator::Options options;
        options.stepFraction = stepFraction;
        options.exactSum = exactSum;
        options.numThreads = 1;

        schwan::Separator separator (spec, modelFile, options);

        std::vector<juce::AudioBuffer<float>> result (3);
        for (auto& r : result)
            r.setSize (2, length);

        juce::int64 expectedStart = 0;
        bool inOrder = true;

        const bool finished = separator.process (mix,
            [&] (juce::int64 start, const std::vector<juce::AudioBuffer<float>>& stems, int numSamples)
            {
                inOrder = inOrder && start == expectedStart && start + numSamples <= length;
                if (start + numSamples <= length)
                    for (int s = 0; s < 3; ++s)
                        for (int ch = 0; ch < 2; ++ch)
                            result[(size_t) s].copyFrom (ch, (int) start, stems[(size_t) s], ch, 0, numSamples);
                expectedStart = start + numSamples;
            },
            [] (double) { return true; });

        check (finished && inOrder && expectedStart == length, "every sample delivered once, in order");

        double worstGain = 0.0, worstSum = 0.0;
        for (int ch = 0; ch < 2; ++ch)
            for (int n = 0; n < length; ++n)
            {
                const float in = mix.getSample (ch, n);
                float sum = 0.0f;

                for (int s = 0; s < 3; ++s)
                {
                    const float out = result[(size_t) s].getSample (ch, n);
                    sum += out;

                    // With exactSum the leftover 10% lands in "other" (index 1).
                    const float expected = (exactSum && s == 1 ? 0.4f : gains[s]) * in;
                    worstGain = juce::jmax (worstGain, (double) std::abs (out - expected));
                }

                worstSum = juce::jmax (worstSum, (double) std::abs (sum - (exactSum ? in : 0.9f * in)));
            }

        const juce::String label = exactSum ? "exact-sum on: " : "exact-sum off: ";
        check (worstGain < 2.0e-4, label + "each stem is the right share of the input (worst error " + juce::String (worstGain, 7) + ")");
        check (worstSum < (exactSum ? 2.0e-6 : 3.0e-4), label + "stems add up (worst error " + juce::String (worstSum, 8) + ")");
    }
}

void testStopping (const juce::File& modelFile)
{
    std::cout << "Stopping" << std::endl;

    juce::AudioBuffer<float> mix (2, 200000);
    mix.clear();

    schwan::StopToken token;
    schwan::Separator::Options options;
    options.numThreads = 1;
    options.stopToken = &token;
    schwan::Separator separator (testSpec(), modelFile, options);

    int blocks = 0;
    const auto sink = [&] (juce::int64, const std::vector<juce::AudioBuffer<float>>&, int) { ++blocks; };

    // Stop from "another thread" after the third chunk.
    bool finished = separator.process (mix, sink, [&] (double) { if (blocks == 3) token.requestStop(); return true; });
    check (! finished && blocks == 3, "a stop request ends the run after the current chunk");

    blocks = 0;
    finished = separator.process (mix, sink, [] (double) { return true; });
    check (! finished && blocks == 0, "a stopped token keeps refusing work until it is reset");

    token.reset();
    finished = separator.process (mix, sink, [] (double) { return true; });
    check (finished && blocks > 10, "after a reset the same separator runs to the end");
}

void testFilePipeline (const juce::File& modelFile, const juce::File& scratch)
{
    std::cout << "File to stem folder and back" << std::endl;

    // 48 kHz mono source: exercises resampling and the mono-to-stereo path.
    const int length = 48000 * 2;
    juce::AudioBuffer<float> source (1, length);
    for (int n = 0; n < length; ++n)
        source.setSample (0, n, 0.5f * std::sin (2.0f * juce::MathConstants<float>::pi * 440.0f * (float) n / 48000.0f));

    const auto input = scratch.getChildFile ("tone 48k.wav");
    writeWav (input, source, 48000.0);

    const auto outDir = scratch.getChildFile ("stems");
    juce::String error;
    const bool ok = schwan::separateFileToFolder (input, outDir, testPipeline (modelFile), cpuOnly(), nullptr, error);
    check (ok, "separation succeeded" + (error.isNotEmpty() ? " (" + error + ")" : juce::String()));
    if (! ok)
        return;

    auto set = schwan::StemSet::load (outDir, error);
    check (set != nullptr, "stem folder opens" + (error.isNotEmpty() ? " (" + error + ")" : juce::String()));
    if (set == nullptr)
        return;

    check (set->stems.size() == 3 && set->stems[0].name == "vocals" && set->stems[1].name == "bass" && set->stems[2].name == "other",
           "stems are listed vocals, bass, other");
    check (std::abs (set->numSamples - 88200) <= 2, "resampled to 44.1 kHz (" + juce::String (set->numSamples) + " samples)");
    check (set->stems[0].file.getFileName() == "tone 48k (Vocals).wav", "stem files are named after the song");
    check (! set->stems[1].silent && set->stems[1].peak > 0.2f && set->stems[1].peak < 0.3f, "bass peak is half the input's");

    // A 440 Hz tone at 0.5: after the first few milliseconds the bass stem should be the same tone at 0.25.
    double worst = 0.0;
    for (juce::int64 n = 2000; n < set->numSamples - 2000; n += 7)
    {
        const double expected = 0.25 * std::sin (2.0 * juce::MathConstants<double>::pi * 440.0 * (double) n / 44100.0);
        worst = juce::jmax (worst, std::abs (set->stems[1].sample (n, 0) - expected), std::abs (set->stems[1].sample (n, 1) - expected));
    }
    check (worst < 5.0e-3, "memory-mapped bass stem holds the expected audio (worst error " + juce::String (worst, 5) + ")");
    check (set->stems[1].sample (-1, 0) == 0.0f && set->stems[1].sample (set->numSamples + 10, 1) == 0.0f, "reads outside the file are silent");

    float overviewPeak = 0.0f;
    for (float v : set->stems[1].overview)
        overviewPeak = juce::jmax (overviewPeak, v);
    check (overviewPeak > 0.2f && overviewPeak < 0.3f, "waveform overview is filled in");
}
/** A band-limited test signal (so that converting its sample rate and back loses nothing). */
float tones (double seconds, int channel)
{
    static const double frequencies[] = { 110.0, 523.0, 1318.0, 3520.0, 7040.0, 11000.0 };
    double value = 0.0;
    for (int i = 0; i < 6; ++i)
        value += std::sin (2.0 * juce::MathConstants<double>::pi * frequencies[i] * seconds + i + channel * 0.7) / (i + 2.0);
    return (float) (0.5 * value);
}

void testExtraStems (const juce::File& modelFile, const juce::File& oneStemModel, const juce::File& scratch)
{
    std::cout << "Extra stems taken out of \"other\"" << std::endl;

    const int length = 44100 * 2;
    juce::AudioBuffer<float> song (2, length);
    for (int ch = 0; ch < 2; ++ch)
        for (int n = 0; n < length; ++n)
            song.setSample (ch, n, tones (n / 44100.0, ch));

    const auto input = scratch.getChildFile ("Eight.wav");
    writeWav (input, song, 44100.0);

    // Base: bass 0.5, vocals 0.1, other 0.4 of the input. Each extra model halves what it is given,
    // so synth = 0.2, then orchestral = 0.1, leaving other = 0.1. The synth model runs at 48 kHz.
    auto pipeline = testPipeline (modelFile);

    auto synth = testSpec();
    synth.id = "test-synth";
    synth.stems = { "synth" };
    synth.sampleRate = 48000.0;
    synth.fileOverride = oneStemModel;

    auto orchestral = synth;
    orchestral.id = "test-orchestral";
    orchestral.stems = { "orchestral" };
    orchestral.sampleRate = 44100.0;

    pipeline.extras = { synth, orchestral };
    check (pipeline.id() == "test-gains+test-synth+test-orchestral", "pipeline id names every model");

    const auto outDir = scratch.getChildFile ("eight");
    const auto baseDir = scratch.getChildFile ("eight-base");
    outDir.deleteRecursively();
    baseDir.deleteRecursively();

    juce::String error;
    juce::StringArray stages;
    double lastProgress = 0.0;
    bool progressMonotonic = true;

    const auto progress = [&] (double p, const juce::String& text)
    {
        progressMonotonic = progressMonotonic && p >= lastProgress - 1.0e-9 && p <= 1.0;
        lastProgress = p;
        stages.addIfNotAlreadyThere (text.upToFirstOccurrenceOf (" - ", false, false));
        return true;
    };

    bool ok = schwan::separateFileToFolder (input, outDir, pipeline, cpuOnly(), progress, error, nullptr, baseDir);
    check (ok, "separation with two extra models succeeded" + (error.isNotEmpty() ? " (" + error + ")" : juce::String()));
    if (! ok)
        return;

    check (progressMonotonic && lastProgress == 1.0, "progress only moves forward and ends at 100%");
    check (stages.contains ("Separating synth from the rest") && stages.contains ("Separating orchestral from the rest"),
           "each extra model reports its own stage");

    auto base = schwan::StemSet::load (baseDir, error);
    check (base != nullptr && base->stems.size() == 3, "the base result is a complete stem folder of its own");

    auto set = schwan::StemSet::load (outDir, error);
    check (set != nullptr, "stem folder opens" + (error.isNotEmpty() ? " (" + error + ")" : juce::String()));
    if (set == nullptr)
        return;

    juce::StringArray order;
    for (auto& stem : set->stems)
        order.add (stem.name);
    check (order.joinIntoString (",") == "vocals,bass,other,synth,orchestral", "stems are ordered vocals, bass, other, synth, orchestral");
    check (set->modelId == pipeline.id(), "the folder records which models made it");

    const float expected[] = { 0.1f, 0.5f, 0.1f, 0.2f, 0.1f };
    double worstShare = 0.0, worstSum = 0.0;

    for (juce::int64 n = 0; n < set->numSamples; ++n)
        for (int ch = 0; ch < 2; ++ch)
        {
            const float in = song.getSample (ch, (int) n);
            float sum = 0.0f;

            for (size_t s = 0; s < set->stems.size(); ++s)
            {
                const float value = set->stems[s].sample (n, ch);
                sum += value;

                // Away from the very ends, where sample-rate conversion has less to work with.
                if (n > 400 && n < set->numSamples - 400)
                    worstShare = juce::jmax (worstShare, (double) std::abs (value - expected[s] * in));
            }

            worstSum = juce::jmax (worstSum, (double) std::abs (sum - in));
        }

    check (worstShare < 3.0e-3, "every stem is the right share of the input, through the 48 kHz model too (worst error "
                                    + juce::String (worstShare, 6) + ")");
    check (worstSum < 3.0e-6, "the eight-stem result still adds up to the input (worst error " + juce::String (worstSum, 8) + ")");

    check (set->stems[0].file.getFileName() == "Eight (Vocals).wav" && set->stems[3].file.getFileName() == "Eight (Synth).wav",
           "extra stems are named like the others");

    // A second run finds the six-stem result and only does the extra models.
    stages.clear();
    lastProgress = 0.0;
    outDir.deleteRecursively();
    const auto baseTime = baseDir.getChildFile ("stems.json").getLastModificationTime();

    ok = schwan::separateFileToFolder (input, outDir, pipeline, cpuOnly(), progress, error, nullptr, baseDir);
    check (ok && ! stages.contains ("Separating") && ! stages.contains ("Reading Eight.wav")
               && baseDir.getChildFile ("stems.json").getLastModificationTime() == baseTime,
           "a finished six-stem result is reused, not recomputed");
    check (schwan::StemSet::load (outDir, error) != nullptr, "and the result opens again");
}

void testSilence (const juce::File& modelFile)
{
    std::cout << "Silent chunks" << std::endl;

    // Sound only in the last third: the first chunks are silent and must come out silent.
    const int length = 60000;
    juce::AudioBuffer<float> mix (2, length);
    mix.clear();
    for (int ch = 0; ch < 2; ++ch)
        for (int n = 40000; n < length; ++n)
            mix.setSample (ch, n, tones (n / 44100.0, ch));

    schwan::Separator::Options options;
    options.numThreads = 1;
    schwan::Separator separator (testSpec(), modelFile, options);

    juce::AudioBuffer<float> bass (2, length);
    separator.process (mix,
        [&] (juce::int64 start, const std::vector<juce::AudioBuffer<float>>& stems, int count)
        {
            for (int ch = 0; ch < 2; ++ch)
                bass.copyFrom (ch, (int) start, stems[0], ch, 0, count);
        },
        nullptr);

    double worst = 0.0;
    for (int n = 0; n < length; ++n)
        worst = juce::jmax (worst, (double) std::abs (bass.getSample (0, n) - 0.5f * mix.getSample (0, n)));

    check (bass.getMagnitude (0, 0, 20000) == 0.0f, "nothing in, nothing out");
    check (worst < 2.0e-4, "skipping silent chunks does not disturb their neighbours (worst error " + juce::String (worst, 7) + ")");
    check (schwan::Separator::countChunks (testSpec(), options, length) == 7, "chunk count for a 60000-sample signal");
}

void testBackendChoice (const juce::File& modelFile, const juce::File& scratch)
{
    std::cout << "CPU or Core ML" << std::endl;

    juce::AudioBuffer<float> signal (2, 50000);
    for (int ch = 0; ch < 2; ++ch)
        for (int n = 0; n < signal.getNumSamples(); ++n)
            signal.setSample (ch, n, tones (n / 44100.0, ch));

    auto model = testSpec();
    model.fileOverride = modelFile;

    schwan::SeparationSettings settings;
    settings.numThreads = 1;
    settings.retestBackend = true;

    juce::String status;
    const auto first = schwan::chooseBackend (model, signal, settings, [&] (const juce::String& text) { status = text; return true; });

   #if JUCE_MAC
    std::cout << "        " << first.note << std::endl;
    check (first.measured && first.cpuSeconds > 0.0 && first.note.isNotEmpty(), "both backends were timed");
    check (! first.useCoreML || first.agreementDb >= 40.0, "Core ML is only chosen when its output matches the CPU's");
    check (scratch.getChildFile ("backend.json").existsAsFile(), "the result is written down");

    settings.retestBackend = false;
    status.clear();
    const auto second = schwan::chooseBackend (model, signal, settings, [&] (const juce::String& text) { status = text; return true; });
    check (! second.measured && second.useCoreML == first.useCoreML && status.isEmpty(), "and reused the next time without testing again");

    // The plugin never starts the test itself: with nothing on record it stays on the CPU.
    auto untested = model;
    untested.id = "test-never-measured";
    settings.measureBackendIfUnknown = false;
    const auto third = schwan::chooseBackend (untested, signal, settings, [&] (const juce::String& text) { status = text; return true; });
    check (! third.useCoreML && ! third.measured && status.isEmpty() && third.note.contains ("no speed test"),
           "without a speed test on record, and not allowed to run one, it is the CPU");
   #else
    juce::ignoreUnused (scratch);
    check (! first.useCoreML && ! first.measured, "always the CPU where there is no Core ML");
   #endif
}
} // namespace

int main (int argc, char* argv[])
{
    if (argc < 3)
    {
        std::cerr << "usage: schwanstems_tests <gains-model.onnx> <scratch folder>\n";
        return 2;
    }

    const auto cwd = juce::File::getCurrentWorkingDirectory();
    const auto modelFile = cwd.getChildFile (argv[1]);
    const auto scratch = cwd.getChildFile (argv[2]);
    scratch.createDirectory();

    // Keep anything the engine remembers (which backend is faster, compiled Core ML models)
    // inside the scratch folder.
    setenv ("SCHWANSTEMS_DATA_DIR", scratch.getFullPathName().toRawUTF8(), 1);

    try
    {
        testStft();
        testSeparator (modelFile, 0.5, 100000);     // several chunks, half overlap
        testSeparator (modelFile, 0.75, 70001);     // quarter overlap, odd length
        testSeparator (modelFile, 0.5, 5000);       // shorter than one chunk
        testStopping (modelFile);
        testSilence (modelFile);
        testFilePipeline (modelFile, scratch);
        testBackendChoice (modelFile, scratch);

        if (argc > 3)
            testExtraStems (modelFile, cwd.getChildFile (argv[3]), scratch);
    }
    catch (const std::exception& e)
    {
        std::cout << "  FAIL  exception: " << e.what() << std::endl;
        ++failures;
    }

    std::cout << (failures == 0 ? "All engine tests passed." : juce::String (failures) + " check(s) failed.") << std::endl;
    return failures == 0 ? 0 : 1;
}
