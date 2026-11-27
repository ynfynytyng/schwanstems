// Drives the plugin's processor the way a host would and checks what comes out of each bus.
//
//   schwanstems_plugin_tests <gains-model.onnx> <scratch folder> [editor.png] [one-stem-gains-model.onnx]
//
// Uses the stand-in model from tests/make_test_model.py --mode gains: with exact-sum on, its
// stems are vocals = 0.1 x input, bass = 0.5 x input, other = 0.4 x input.

#include "../src/PluginProcessor.h"
#include "../src/PluginEditor.h"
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

struct FakePlayHead final : juce::AudioPlayHead
{
    bool playing = false;
    juce::int64 timeInSamples = 0;

    juce::Optional<PositionInfo> getPosition() const override
    {
        PositionInfo info;
        info.setIsPlaying (playing);
        info.setTimeInSamples (timeInSamples);
        return info;
    }
};

constexpr int songLength = 3 * 44100;

float songSample (double frame, int channel)
{
    // Slow enough to interpolate well, different in each channel.
    const double f = channel == 0 ? 190.0 : 310.0;
    return 0.6f * (float) std::sin (2.0 * juce::MathConstants<double>::pi * f * frame / 44100.0);
}

void setParam (SchwanStemsProcessor& p, const juce::String& id, float plainValue)
{
    auto* param = p.apvts.getParameter (id);
    param->setValueNotifyingHost (param->convertTo0to1 (plainValue));
}

bool waitForStems (SchwanStemsProcessor& p)
{
    for (int i = 0; i < 400 && p.getStems() == nullptr; ++i)
        juce::Thread::sleep (25);
    return p.getStems() != nullptr;
}

/** Runs `blocks` blocks from `startSample` on the host timeline and returns the last one. */
juce::AudioBuffer<float> run (SchwanStemsProcessor& p, FakePlayHead& head, juce::int64 startSample, int blocks, int blockSize = 512)
{
    juce::AudioBuffer<float> buffer (p.getTotalNumOutputChannels(), blockSize);
    juce::MidiBuffer midi;

    for (int b = 0; b < blocks; ++b)
    {
        head.timeInSamples = startSample + (juce::int64) b * blockSize;
        buffer.clear();
        p.processBlock (buffer, midi);
    }

    return buffer;
}

/** Largest difference between a stereo bus and `gain` x the song, for a block starting at `startFrame`. */
double busError (const juce::AudioBuffer<float>& buffer, int bus, float gain, double startFrame, double ratio = 1.0)
{
    double worst = 0.0;
    for (int ch = 0; ch < 2; ++ch)
        for (int n = 0; n < buffer.getNumSamples(); ++n)
            worst = juce::jmax (worst, (double) std::abs (buffer.getSample (bus * 2 + ch, n) - gain * songSample (startFrame + n * ratio, ch)));
    return worst;
}

double busPeak (const juce::AudioBuffer<float>& buffer, int bus)
{
    return juce::jmax (buffer.getMagnitude (bus * 2, 0, buffer.getNumSamples()), buffer.getMagnitude (bus * 2 + 1, 0, buffer.getNumSamples()));
}
} // namespace

int main (int argc, char* argv[])
{
    if (argc < 3)
    {
        std::cerr << "usage: schwanstems_plugin_tests <gains-model.onnx> <scratch folder>\n";
        return 2;
    }

    juce::ScopedJuceInitialiser_GUI gui;

    const auto cwd = juce::File::getCurrentWorkingDirectory();
    const auto modelFile = cwd.getChildFile (argv[1]);
    const auto scratch = cwd.getChildFile (argv[2]);
    scratch.createDirectory();

    // Model files, remembered settings and the like stay inside the scratch folder.
    setenv ("SCHWANSTEMS_DATA_DIR", scratch.getChildFile ("data").getFullPathName().toRawUTF8(), 1);

    // Make a song and separate it with the stand-in model.
    const auto songFile = scratch.getChildFile ("Test Song.wav");
    {
        juce::AudioBuffer<float> song (2, songLength);
        for (int ch = 0; ch < 2; ++ch)
            for (int n = 0; n < songLength; ++n)
                song.setSample (ch, n, songSample (n, ch));

        songFile.deleteFile();
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::OutputStream> stream = songFile.createOutputStream();
        auto writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions().withSampleRate (44100.0).withNumChannels (2).withBitsPerSample (24));
        writer->writeFromAudioSampleBuffer (song, 0, songLength);
    }

    schwan::Pipeline pipeline;
    pipeline.base.id = "test-gains";
    pipeline.base.fftSize = 512;
    pipeline.base.hop = 128;
    pipeline.base.chunkSamples = 16384;
    pipeline.base.stems = { "bass", "other", "vocals" };
    pipeline.base.fileOverride = modelFile;

    schwan::SeparationSettings settings;
    settings.compute = schwan::Compute::cpu;

    const auto stemFolder = scratch.getChildFile ("plugin-stems");
    juce::String error;
    const bool separated = schwan::separateFileToFolder (songFile, stemFolder, pipeline, settings, nullptr, error);
    check (separated, "test song separated" + (error.isNotEmpty() ? " (" + error + ")" : juce::String()));
    if (! separated)
        return 1;

    // A saved session that points at those stems.
    juce::MemoryBlock session;
    {
        SchwanStemsProcessor writer;
        juce::MemoryBlock blank;
        writer.getStateInformation (blank);
        auto xml = juce::AudioProcessor::getXmlFromBinary (blank.getData(), (int) blank.getSize());
        xml->setAttribute ("stemFolder", stemFolder.getFullPathName());
        xml->setAttribute ("sourcePath", songFile.getFullPathName());
        juce::AudioProcessor::copyXmlToBinary (*xml, session);
    }

    std::cout << "Playback at 44.1 kHz" << std::endl;
    {
        SchwanStemsProcessor p;
        FakePlayHead head;
        p.setPlayHead (&head);
        p.setStateInformation (session.getData(), (int) session.getSize());
        check (waitForStems (p), "stems reopen from a saved session");
        check (p.getSourceName() == "Test Song.wav", "the session remembers the song");

        const auto stems = p.getStems();
        check (stems != nullptr && stems->stems.size() == 3 && stems->stems[0].name == "vocals" && stems->stems[1].name == "bass"
                   && stems->stems[2].name == "other", "rows are vocals, bass, other");

        check (p.getBusCount (false) == 9 && p.getTotalNumOutputChannels() == 18, "one mix bus and eight stem buses");
        p.setRateAndBufferSizeDetails (44100.0, 512);
        p.prepareToPlay (44100.0, 512);

        auto out = run (p, head, 0, 4);
        check (out.getMagnitude (0, out.getNumSamples()) == 0.0f, "silent while the host is stopped");

        head.playing = true;
        out = run (p, head, 20000, 6);
        const double at = 20000 + 5 * 512;
        check (busError (out, 0, 1.0f, at) < 2.0e-3, "mix bus plays the whole song in time with the host (error " + juce::String (busError (out, 0, 1.0f, at), 6) + ")");
        check (busPeak (out, 1) == 0.0 && busPeak (out, 2) == 0.0 && busPeak (out, 3) == 0.0, "stem buses are silent with Multi-out off");

        setParam (p, "multiOut", 1.0f);
        out = run (p, head, 20000, 6);
        check (busPeak (out, 0) == 0.0, "Multi-out: nothing on the mix bus");
        check (busError (out, 1, 0.1f, at) < 1.0e-3 && busError (out, 2, 0.5f, at) < 1.0e-3 && busError (out, 3, 0.4f, at) < 1.0e-3,
               "Multi-out: each stem on its own bus at the right level");
        check (busPeak (out, 4) == 0.0 && busPeak (out, 8) == 0.0, "Multi-out: unused buses are silent");

        setParam (p, SchwanStemsProcessor::muteId (1), 1.0f);
        out = run (p, head, 20000, 12);
        check (busPeak (out, 2) == 0.0 && busError (out, 1, 0.1f, 20000 + 11 * 512) < 1.0e-3, "mute silences only that stem");
        setParam (p, SchwanStemsProcessor::muteId (1), 0.0f);

        setParam (p, SchwanStemsProcessor::soloId (2), 1.0f);
        out = run (p, head, 20000, 12);
        check (busPeak (out, 1) == 0.0 && busPeak (out, 2) == 0.0 && busError (out, 3, 0.4f, 20000 + 11 * 512) < 1.0e-3, "solo leaves only that stem");
        setParam (p, SchwanStemsProcessor::soloId (2), 0.0f);

        setParam (p, SchwanStemsProcessor::gainId (1), -6.0f);
        out = run (p, head, 20000, 12);
        check (busError (out, 2, 0.5f * juce::Decibels::decibelsToGain (-6.0f), 20000 + 11 * 512) < 1.0e-3, "stem level is applied");
        setParam (p, SchwanStemsProcessor::gainId (1), 0.0f);
        setParam (p, "multiOut", 0.0f);

        p.setOffsetSeconds (0.5);
        out = run (p, head, 44100, 12);
        check (busError (out, 0, 1.0f, 44100 - 22050 + 11 * 512) < 2.0e-3, "start offset shifts the song along the timeline");
        out = run (p, head, 1000, 12);
        check (busPeak (out, 0) == 0.0, "silent before the song starts");
        p.setOffsetSeconds (0.0);

        out = run (p, head, songLength + 44100, 12);
        check (busPeak (out, 0) == 0.0, "silent after the song ends");

        // The plugin's own transport.
        head.playing = false;
        run (p, head, 0, 12);
        p.seekPreview (1.0);
        p.setPreviewPlaying (true);
        out = run (p, head, 0, 12);
        check (busError (out, 0, 1.0f, 44100 + 11 * 512) < 2.0e-3, "preview plays from where it was told to, with the host stopped");
        check (std::abs (p.getPlayheadSeconds() - (1.0 + 11 * 512 / 44100.0)) < 0.001, "playhead position is reported");
        p.setPreviewPlaying (false);
        out = run (p, head, 0, 12);
        check (busPeak (out, 0) == 0.0, "preview stops");

        setParam (p, "followHost", 0.0f);
        head.playing = true;
        out = run (p, head, 20000, 12);
        check (busPeak (out, 0) == 0.0, "ignores the host transport with Follow host off");
        setParam (p, "followHost", 1.0f);

        // Save and restore.
        setParam (p, "multiOut", 1.0f);
        setParam (p, SchwanStemsProcessor::gainId (0), -12.0f);
        p.setOffsetSeconds (2.25);
        juce::MemoryBlock saved;
        p.getStateInformation (saved);

        SchwanStemsProcessor q;
        q.setStateInformation (saved.getData(), (int) saved.getSize());
        check (waitForStems (q), "a second instance restores the stems");
        check (q.apvts.getRawParameterValue ("multiOut")->load() > 0.5f
                   && std::abs (q.apvts.getRawParameterValue (SchwanStemsProcessor::gainId (0))->load() + 12.0f) < 0.05f
                   && std::abs (q.getOffsetSeconds() - 2.25) < 1.0e-9, "parameters and start offset are restored");
    }

    std::cout << "Playback at 48 kHz" << std::endl;
    {
        SchwanStemsProcessor p;
        FakePlayHead head;
        p.setPlayHead (&head);
        p.setStateInformation (session.getData(), (int) session.getSize());
        waitForStems (p);
        p.setRateAndBufferSizeDetails (48000.0, 256);
        p.prepareToPlay (48000.0, 256);

        head.playing = true;
        const auto out = run (p, head, 48000, 8, 256);
        const double ratio = 44100.0 / 48000.0;
        const double error = busError (out, 0, 1.0f, (48000 + 7 * 256) * ratio, ratio);
        check (error < 3.0e-3, "stays in time when the host runs at 48 kHz (error " + juce::String (error, 6) + ")");

        // A block larger than the host promised must still work.
        const auto big = run (p, head, 96000, 2, 4096);
        check (busError (big, 0, 1.0f, (96000 + 4096) * ratio, ratio) < 3.0e-3, "copes with blocks larger than announced");
    }

    std::cout << "Settings and model files" << std::endl;
    {
        SchwanStemsProcessor p;
        check (p.getCompute() == 0 && p.getExtraStems(), "defaults: Auto, extra stems on");
        p.setCompute (2);
        p.setExtraStems (false);
        juce::MemoryBlock saved;
        p.getStateInformation (saved);

        SchwanStemsProcessor q;
        q.setStateInformation (saved.getData(), (int) saved.getSize());
        check (q.getCompute() == 2 && ! q.getExtraStems(), "compute choice and extra-stems switch are saved with the session");

        // A session from v0.1, which had a Core ML on/off switch.
        auto xml = juce::AudioProcessor::getXmlFromBinary (saved.getData(), (int) saved.getSize());
        xml->removeAttribute ("compute");
        xml->setAttribute ("coreML", true);
        juce::MemoryBlock old;
        juce::AudioProcessor::copyXmlToBinary (*xml, old);
        SchwanStemsProcessor r;
        r.setStateInformation (old.getData(), (int) old.getSize());
        check (r.getCompute() == 2, "a v0.1 session with Core ML on still means Core ML");

        // Dropping model files on the plugin installs the ones it knows.
        const auto drop = scratch.getChildFile ("drop");
        drop.createDirectory();
        const auto good = drop.getChildFile ("schwanstems_synth.onnx");
        const auto small = drop.getChildFile ("schwanstems_orchestral.onnx");
        const auto unknown = drop.getChildFile ("something_else.onnx");
        good.replaceWithData (juce::MemoryBlock (1200 * 1024, true).getData(), 1200 * 1024);
        small.replaceWithText ("not a model");
        unknown.replaceWithData (juce::MemoryBlock (1200 * 1024, true).getData(), 1200 * 1024);

        check (p.getNumExtraModelsInstalled() == 0, "no extra models to begin with");
        const auto message = p.installModelFiles ({ good.getFullPathName(), small.getFullPathName(), unknown.getFullPathName() });
        std::cout << "        " << message << std::endl;
        check (p.getNumExtraModelsInstalled() == 1 && schwan::ModelSpec::synth().isInstalled() && ! schwan::ModelSpec::orchestral().isInstalled(),
               "a known model file is installed; a truncated one and an unknown one are not");
        check (message.contains ("Installed Synth") && message.contains ("too small") && message.contains ("not a model file this plugin knows"),
               "and the message says what happened to each");
        check (p.getNotice() == message, "the message is kept for the status line");
        schwan::ModelSpec::synth().localFile().deleteFile();

        // The six-stem model can come as the published file or as this project's own conversion;
        // the conversion is used when both are there.
        const auto base = schwan::ModelSpec::bsRoformerSw6();
        check (! base.isInstalled() && base.localFile().getFileName() == "bs_roformer_sw_6stem_fp16.onnx", "six-stem model: the published file by default");
        const auto own = drop.getChildFile ("schwanstems_six_stems.onnx");
        own.replaceWithData (juce::MemoryBlock (1200 * 1024, true).getData(), 1200 * 1024);
        check (p.installModelFiles ({ own.getFullPathName() }).contains ("Installed") && base.isInstalled()
                   && base.localFile().getFileName() == "schwanstems_six_stems.onnx",
               "six-stem model: the project's own conversion is installed by dropping it, and then preferred");
        base.localFile().deleteFile();
    }

    // With a one-stem stand-in for the extra models: five stems (vocals, bass, other, synth, orchestral).
    juce::MemoryBlock extraSession;
    if (argc > 4)
    {
        std::cout << "Extra stems on their own outputs" << std::endl;

        auto withExtras = pipeline;
        auto synth = pipeline.base;
        synth.id = "test-synth";
        synth.stems = { "synth" };
        synth.sampleRate = 48000.0;
        synth.fileOverride = cwd.getChildFile (argv[4]);
        auto orchestral = synth;
        orchestral.id = "test-orchestral";
        orchestral.stems = { "orchestral" };
        orchestral.sampleRate = 44100.0;
        withExtras.extras = { synth, orchestral };

        const auto folder = scratch.getChildFile ("plugin-stems-extra");
        const bool ok = schwan::separateFileToFolder (songFile, folder, withExtras, settings, nullptr, error);
        check (ok, "test song separated with extra stems" + (error.isNotEmpty() ? " (" + error + ")" : juce::String()));

        if (ok)
        {
            auto xml = juce::AudioProcessor::getXmlFromBinary (session.getData(), (int) session.getSize());
            xml->setAttribute ("stemFolder", folder.getFullPathName());
            juce::AudioProcessor::copyXmlToBinary (*xml, extraSession);

            SchwanStemsProcessor p;
            FakePlayHead head;
            p.setPlayHead (&head);
            p.setStateInformation (extraSession.getData(), (int) extraSession.getSize());
            check (waitForStems (p) && p.getStems()->stems.size() == 5, "five stems open");
            p.setRateAndBufferSizeDetails (44100.0, 512);
            p.prepareToPlay (44100.0, 512);
            setParam (p, "multiOut", 1.0f);
            head.playing = true;

            const auto out = run (p, head, 30000, 8);
            const double at = 30000 + 7 * 512;
            // vocals 0.1, bass 0.5, other 0.1, synth 0.2, orchestral 0.1 of the song.
            const double worst = juce::jmax (juce::jmax (busError (out, 1, 0.1f, at), busError (out, 2, 0.5f, at), busError (out, 3, 0.1f, at)),
                                             busError (out, 4, 0.2f, at), busError (out, 5, 0.1f, at));
            check (worst < 3.0e-3, "each of the five stems is on its own bus at the right level (worst error " + juce::String (worst, 6) + ")");

            setParam (p, "multiOut", 0.0f);
            const auto mixed = run (p, head, 30000, 8);
            check (busError (mixed, 0, 1.0f, at) < 2.0e-3, "and together they are the whole song again");
        }
    }

    if (argc > 3)
    {
        std::cout << "Editor" << std::endl;
        SchwanStemsProcessor p;
        const auto& state = extraSession.getSize() > 0 ? extraSession : session;
        p.setStateInformation (state.getData(), (int) state.getSize());
        waitForStems (p);

        std::unique_ptr<juce::AudioProcessorEditor> editor (p.createEditor());
        check (editor != nullptr && editor->getWidth() > 400, "editor opens");

        if (editor != nullptr)
        {
            juce::MessageManager::getInstance()->runDispatchLoopUntil (200);
            const auto image = editor->createComponentSnapshot (editor->getLocalBounds(), true, 2.0f);
            const auto file = cwd.getChildFile (argv[3]);
            file.deleteFile();
            juce::FileOutputStream stream (file);
            check (stream.openedOk() && juce::PNGImageFormat().writeImageToStream (image, stream), "editor snapshot written to " + file.getFileName());
        }
    }

    std::cout << (failures == 0 ? "All plugin tests passed." : juce::String (failures) + " check(s) failed.") << std::endl;
    return failures == 0 ? 0 : 1;
}
