#include "Separation.h"
#include "AudioLoader.h"

#include <juce_cryptography/juce_cryptography.h>
#include <filesystem>
#include <limits>

namespace schwan
{

namespace
{
Separator::Options makeOptions (const SeparationSettings& settings, bool coreML, bool exactSum)
{
    Separator::Options options;
    options.stepFraction = settings.stepFraction;
    options.exactSum = exactSum;
    options.useCoreML = coreML;
    options.coreMLUnits = settings.coreMLUnits;
    options.numThreads = settings.numThreads;
    options.useMemoryArena = settings.useMemoryArena;
    options.verbose = settings.verbose;
    options.stopToken = settings.stopToken;
    return options;
}

juce::String formatRemaining (double seconds)
{
    if (seconds < 60.0)
        return "less than a minute left";

    const int minutes = juce::roundToInt (seconds / 60.0);
    return "about " + juce::String (minutes) + (minutes == 1 ? " minute left" : " minutes left");
}

/** Converts a stereo buffer between sample rates. `outLength` < 0 picks the natural length. */
juce::AudioBuffer<float> resampleBuffer (const juce::AudioBuffer<float>& in, double fromRate, double toRate, int outLength)
{
    const double ratio = fromRate / toRate;
    const int length = outLength >= 0 ? outLength
                                      : juce::jmax (1, (int) std::floor ((double) in.getNumSamples() / ratio));
    juce::AudioBuffer<float> out (in.getNumChannels(), length);

    if (std::abs (ratio - 1.0) < 1.0e-9)
    {
        out.clear();
        for (int ch = 0; ch < in.getNumChannels(); ++ch)
            out.copyFrom (ch, 0, in, ch, 0, juce::jmin (length, in.getNumSamples()));
        return out;
    }

    for (int ch = 0; ch < in.getNumChannels(); ++ch)
        resampleSinc (in.getReadPointer (ch), in.getNumSamples(), out.getWritePointer (ch), length, ratio);

    return out;
}

/** Writes one stem as a 32-bit float stereo WAV and keeps track of its level. */
class StemWriter
{
public:
    bool open (const juce::File& file, double sampleRate)
    {
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::OutputStream> stream = file.createOutputStream();
        if (stream == nullptr)
            return false;

        writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions()
                                                  .withSampleRate (sampleRate)
                                                  .withNumChannels (2)
                                                  .withBitsPerSample (32)
                                                  .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint));
        return writer != nullptr;
    }

    bool write (const juce::AudioBuffer<float>& buffer, int numSamples)
    {
        for (int ch = 0; ch < 2; ++ch)
        {
            const float* data = buffer.getReadPointer (ch);
            for (int n = 0; n < numSamples; ++n)
            {
                sumSquares += (double) data[n] * (double) data[n];
                peak = juce::jmax (peak, std::abs (data[n]));
            }
        }

        return writer->writeFromAudioSampleBuffer (buffer, 0, numSamples);
    }

    /** Closes the file and describes what was written. */
    StemSet::StemRecord finish (const juce::String& name, const juce::String& fileName, juce::int64 totalSamples)
    {
        writer.reset();

        StemSet::StemRecord record;
        record.name = name;
        record.fileName = fileName;
        record.peak = peak;
        record.rms = (float) std::sqrt (sumSquares / juce::jmax (1.0, 2.0 * (double) totalSamples));
        record.silent = record.rms < 0.001f;    // quieter than -60 dBFS overall: nothing there
        return record;
    }

private:
    std::unique_ptr<juce::AudioFormatWriter> writer;
    double sumSquares = 0.0;
    float peak = 0.0f;
};

juce::String stemFileName (const juce::String& songName, const juce::String& stem)
{
    return juce::File::createLegalFileName (songName + " (" + prettyStemName (stem) + ").wav");
}

/** Progress across every model in the pipeline, counted in chunks. */
struct Tracker
{
    std::function<bool (double, const juce::String&)> callback;
    juce::int64 chunksDone = 0, chunksTotal = 1;
    double startedMs = 0.0;

    double fraction() const     { return juce::jlimit (0.0, 1.0, (double) chunksDone / (double) juce::jmax ((juce::int64) 1, chunksTotal)); }

    bool report (const juce::String& text) const
    {
        return callback == nullptr || callback (fraction(), text);
    }

    /** A Separator::Progress for a model that accounts for `stageChunks` of the total. */
    Separator::Progress forStage (const juce::String& label, juce::int64 stageChunks)
    {
        const auto before = chunksDone;

        return [this, label, stageChunks, before] (double p)
        {
            chunksDone = before + (juce::int64) std::llround (p * (double) stageChunks);
            if (startedMs == 0.0)
                startedMs = juce::Time::getMillisecondCounterHiRes();

            juce::String text = label;
            const double elapsed = (juce::Time::getMillisecondCounterHiRes() - startedMs) / 1000.0;
            const double f = fraction();
            if (f > 0.02 && elapsed > 3.0)
                text << " - " << formatRemaining (elapsed * (1.0 - f) / f);

            return report (text);
        };
    }
};

struct PartialFolder
{
    explicit PartialFolder (const juce::File& target)
        : final (target), partial (target.getSiblingFile (target.getFileName() + ".partial"))
    {
        partial.deleteRecursively();
    }

    ~PartialFolder()
    {
        if (! committed)
            partial.deleteRecursively();
    }

    bool commit()
    {
        final.deleteRecursively();
        committed = partial.moveFileTo (final);
        return committed;
    }

    juce::File final, partial;
    bool committed = false;
};

/** Which backend to try for this model, given the user's choice. */
bool wantsCoreML (const ModelSpec& model, const juce::AudioBuffer<float>& signal, const SeparationSettings& settings,
                  const Tracker& tracker, juce::StringArray* summary)
{
    if (settings.compute == Compute::cpu)
        return false;

    if (settings.compute == Compute::coreML)
        return true;

    const auto decision = chooseBackend (model, signal, settings, [&] (const juce::String& text) { return tracker.report (text); });
    if (summary != nullptr && decision.note.isNotEmpty())
        summary->add (model.id + ": " + decision.note);

    return decision.useCoreML;
}

/** The six-stem pass: `mix` in, a complete stem folder out. Returns false on cancel or error. */
bool runBase (const juce::File& source, const juce::AudioBuffer<float>& mix, const juce::File& baseDir, const ModelSpec& base,
              const SeparationSettings& settings, Tracker& tracker, juce::int64 stageChunks,
              juce::String& error, juce::StringArray* summary)
{
    PartialFolder folder (baseDir);
    if (! folder.partial.createDirectory())
    {
        error = "Could not create " + folder.partial.getFullPathName();
        return false;
    }

    const bool coreML = wantsCoreML (base, mix, settings, tracker, summary);

    if (! tracker.report ("Loading the model"))
        return false;

    Separator separator (base, base.localFile(), makeOptions (settings, coreML, settings.exactSum));
    if (summary != nullptr)
        summary->add (base.id + ": ran on " + separator.getBackendDescription());

    const auto songName = source.getFileNameWithoutExtension();
    const int numStems = base.stems.size();
    std::vector<StemWriter> writers ((size_t) numStems);

    for (int s = 0; s < numStems; ++s)
        if (! writers[(size_t) s].open (folder.partial.getChildFile (stemFileName (songName, base.stems[s])), base.sampleRate))
        {
            error = "Could not write to " + folder.partial.getFullPathName();
            return false;
        }

    bool writeFailed = false;
    const auto sink = [&] (juce::int64, const std::vector<juce::AudioBuffer<float>>& stems, int numSamples)
    {
        for (int s = 0; s < numStems; ++s)
            if (! writers[(size_t) s].write (stems[(size_t) s], numSamples))
                writeFailed = true;
    };

    const auto stageProgress = tracker.forStage (numStems == 6 ? "Separating six stems" : "Separating", stageChunks);
    const auto progress = [&] (double p) { return ! writeFailed && stageProgress (p); };

    if (! separator.process (mix, sink, progress))
    {
        if (writeFailed)
            error = "Ran out of disk space (or lost access) while writing stems to " + folder.partial.getFullPathName();
        return false;
    }

    std::vector<StemSet::StemRecord> records;
    for (int index : sortedStemIndices (base.stems))
        records.push_back (writers[(size_t) index].finish (base.stems[index], stemFileName (songName, base.stems[index]),
                                                           (juce::int64) mix.getNumSamples()));

    if (! StemSet::writeIndex (folder.partial, source.getFullPathName(), songName, base.id, base.sampleRate,
                               (juce::int64) mix.getNumSamples(), records))
    {
        error = "Could not write the stem index in " + folder.partial.getFullPathName();
        return false;
    }

    if (! folder.commit())
    {
        error = "Could not move the finished stems to " + baseDir.getFullPathName();
        return false;
    }

    return true;
}

/** The extra models: each takes one more stem out of the base result's "other". */
bool runExtras (const juce::File& baseDir, const juce::File& outDir, const Pipeline& pipeline,
                const SeparationSettings& settings, Tracker& tracker, juce::String& error, juce::StringArray* summary)
{
    const auto baseSet = StemSet::load (baseDir, error);
    if (baseSet == nullptr)
        return false;

    const StemSet::Stem* otherStem = nullptr;
    for (auto& stem : baseSet->stems)
        if (stem.name == "other")
            otherStem = &stem;

    if (otherStem == nullptr)
    {
        error = "The six-stem result has no \"other\" stem to take the extra stems from.";
        return false;
    }

    const double baseRate = baseSet->sampleRate;
    const auto numSamples = (int) baseSet->numSamples;

    juce::AudioBuffer<float> other (2, numSamples);
    for (int ch = 0; ch < 2; ++ch)
    {
        float* data = other.getWritePointer (ch);
        for (int n = 0; n < numSamples; ++n)
            data[n] = otherStem->sample (n, ch);
    }

    PartialFolder folder (outDir);
    if (! folder.partial.createDirectory())
    {
        error = "Could not create " + folder.partial.getFullPathName();
        return false;
    }

    juce::StringArray names;
    std::vector<StemSet::StemRecord> records;

    // The stems the extra models do not touch are shared with the six-stem folder, not copied.
    for (auto& stem : baseSet->stems)
    {
        if (&stem == otherStem)
            continue;

        const auto target = folder.partial.getChildFile (stem.file.getFileName());
        std::error_code linkError;
        std::filesystem::create_hard_link (stem.file.getFullPathName().toStdString(), target.getFullPathName().toStdString(), linkError);

        if (linkError && ! stem.file.copyFileTo (target))
        {
            error = "Could not write to " + folder.partial.getFullPathName();
            return false;
        }

        StemSet::StemRecord record;
        record.name = stem.name;
        record.fileName = stem.file.getFileName();
        record.rms = stem.rms;
        record.peak = stem.peak;
        record.silent = stem.silent;
        names.add (stem.name);
        records.push_back (record);
    }

    const auto writeWhole = [&] (const juce::String& stemName, const juce::AudioBuffer<float>& audio)
    {
        const auto fileName = stemFileName (baseSet->sourceName, stemName);
        StemWriter writer;
        if (! writer.open (folder.partial.getChildFile (fileName), baseRate) || ! writer.write (audio, numSamples))
        {
            error = "Ran out of disk space (or lost access) while writing stems to " + folder.partial.getFullPathName();
            return false;
        }

        names.add (stemName);
        records.push_back (writer.finish (stemName, fileName, numSamples));
        return true;
    };

    for (auto& extra : pipeline.extras)
    {
        const auto stemName = extra.stems[0];
        const auto input = resampleBuffer (other, baseRate, extra.sampleRate, -1);
        const auto stageChunks = Separator::countChunks (extra, makeOptions (settings, false, false), input.getNumSamples());

        const bool coreML = wantsCoreML (extra, input, settings, tracker, summary);

        if (! tracker.report ("Loading the " + stemName + " model"))
            return false;

        Separator separator (extra, extra.localFile(), makeOptions (settings, coreML, false));
        if (summary != nullptr)
            summary->add (extra.id + ": ran on " + separator.getBackendDescription());

        juce::AudioBuffer<float> result (2, input.getNumSamples());
        result.clear();

        const auto sink = [&] (juce::int64 start, const std::vector<juce::AudioBuffer<float>>& stems, int count)
        {
            for (int ch = 0; ch < 2; ++ch)
                result.copyFrom (ch, (int) start, stems[0], ch, 0, count);
        };

        if (! separator.process (input, sink, tracker.forStage ("Separating " + stemName + " from the rest", stageChunks)))
            return false;

        // Back at the song's rate, the new stem comes out of "other".
        const auto stemAudio = resampleBuffer (result, extra.sampleRate, baseRate, numSamples);
        for (int ch = 0; ch < 2; ++ch)
            other.addFrom (ch, 0, stemAudio, ch, 0, numSamples, -1.0f);

        if (! writeWhole (stemName, stemAudio))
            return false;
    }

    if (! writeWhole ("other", other))
        return false;

    std::vector<StemSet::StemRecord> ordered;
    for (int index : sortedStemIndices (names))
        ordered.push_back (records[(size_t) index]);

    if (! StemSet::writeIndex (folder.partial, baseSet->sourcePath, baseSet->sourceName, pipeline.id(), baseRate, numSamples, ordered))
    {
        error = "Could not write the stem index in " + folder.partial.getFullPathName();
        return false;
    }

    if (! folder.commit())
    {
        error = "Could not move the finished stems to " + outDir.getFullPathName();
        return false;
    }

    return true;
}
} // namespace

//==============================================================================
juce::File cacheFolderFor (const juce::File& source, const Pipeline& pipeline, const SeparationSettings& settings)
{
    const auto contentHash = juce::MD5 (source).toHexString();
    const auto description = contentHash + "|" + pipeline.id() + "|" + juce::String (settings.stepFraction, 4)
                           + "|" + juce::String ((int) settings.exactSum);
    const auto key = juce::MD5 (description.toUTF8()).toHexString().substring (0, 12);
    const auto name = juce::File::createLegalFileName (source.getFileNameWithoutExtension()).substring (0, 60);

    return cacheDirectory().getChildFile (name + "-" + key);
}

BackendDecision chooseBackend (const ModelSpec& model, const juce::AudioBuffer<float>& signal,
                               const SeparationSettings& settings,
                               const std::function<bool (const juce::String&)>& report)
{
    BackendDecision decision;

   #if ! JUCE_MAC
    juce::ignoreUnused (model, signal, settings, report);
    decision.note = "Core ML is only available on macOS, so this model runs on the CPU";
    return decision;
   #else
    const auto modelFile = model.localFile();
    const auto store = appDataDirectory().getChildFile ("backend.json");
    auto remembered = juce::JSON::parse (store);

    if (! settings.retestBackend)
    {
        const auto entry = remembered[juce::Identifier (model.id.replaceCharacters ("-+.", "___"))];
        if (entry.isObject() && (juce::int64) entry["modelBytes"] == modelFile.getSize()
            && entry["units"].toString() == settings.coreMLUnits)
        {
            decision.useCoreML     = (bool) entry["coreML"];
            decision.cpuSeconds    = (double) entry["cpuSeconds"];
            decision.coreMLSeconds = (double) entry["coreMLSeconds"];
            decision.agreementDb   = (double) entry["agreementDb"];
            return decision;
        }
    }

    if (! settings.measureBackendIfUnknown && ! settings.retestBackend)
    {
        decision.note = "no speed test has been run for this model, so it stays on the CPU";
        return decision;
    }

    if (report != nullptr && ! report ("Comparing the CPU with Core ML for " + model.displayName))
        return decision;

    // Writes the current state of `decision` into backend.json.
    const auto remember = [&]
    {
        auto all = juce::JSON::parse (store);
        if (all.getDynamicObject() == nullptr)
            all = juce::var (new juce::DynamicObject());

        auto* entry = new juce::DynamicObject();
        entry->setProperty ("coreML", decision.useCoreML);
        entry->setProperty ("cpuSeconds", decision.cpuSeconds);
        entry->setProperty ("coreMLSeconds", decision.coreMLSeconds);
        entry->setProperty ("agreementDb", decision.agreementDb);
        entry->setProperty ("modelBytes", modelFile.getSize());
        entry->setProperty ("units", settings.coreMLUnits);
        entry->setProperty ("note", decision.note);
        all.getDynamicObject()->setProperty (juce::Identifier (model.id.replaceCharacters ("-+.", "___")), juce::var (entry));

        store.getParentDirectory().createDirectory();
        store.replaceWithText (juce::JSON::toString (all));
    };

    // One chunk from the loudest part of the signal.
    const int valid = model.validSamples();
    const int total = signal.getNumSamples();
    int bestStart = 0;
    double bestEnergy = -1.0;

    for (int start = 0; start < juce::jmax (1, total - valid / 2); start += juce::jmax (1, valid / 2))
    {
        const int length = juce::jmin (valid, total - start);
        const double energy = (double) signal.getRMSLevel (0, start, length) * length;
        if (energy > bestEnergy)
        {
            bestEnergy = energy;
            bestStart = start;
        }
    }

    juce::AudioBuffer<float> chunk (2, valid);
    chunk.clear();
    for (int ch = 0; ch < 2; ++ch)
        chunk.copyFrom (ch, 0, signal, ch, bestStart, juce::jmin (valid, total - bestStart));

    enum class Ran { cancelled, onCpu, onCoreML };

    const auto run = [&] (bool coreML, std::vector<juce::AudioBuffer<float>>& output, double& seconds)
    {
        auto options = makeOptions (settings, coreML, false);
        options.skipSilentChunks = false;
        Separator separator (model, modelFile, options);

        seconds = std::numeric_limits<double>::max();

        // Core ML's first run includes warming up, so time its second.
        for (int repeat = 0; repeat < (coreML ? 2 : 1); ++repeat)
        {
            const auto start = juce::Time::getMillisecondCounterHiRes();
            const bool finished = separator.process (chunk,
                [&] (juce::int64, const std::vector<juce::AudioBuffer<float>>& stems, int) { output = stems; },
                nullptr);

            if (! finished)
                return Ran::cancelled;

            seconds = juce::jmin (seconds, (juce::Time::getMillisecondCounterHiRes() - start) / 1000.0);
        }

        return separator.isUsingCoreML() ? Ran::onCoreML : Ran::onCpu;
    };

    std::vector<juce::AudioBuffer<float>> cpuOutput, coreMLOutput;

    try
    {
        if (run (false, cpuOutput, decision.cpuSeconds) == Ran::cancelled)
            return decision;
    }
    catch (const std::exception& e)
    {
        decision.note = "could not test the CPU (" + juce::String (e.what()) + ")";
        return decision;    // the real run will report the problem properly
    }

    // If the Core ML attempt below never returns, this is what stays on record.
    decision.note = "Core ML did not finish its test; staying on the CPU, "
                  + juce::String (decision.cpuSeconds, 1) + " s per chunk";
    remember();

    if (report != nullptr && ! report ("Loading " + model.displayName + " into Core ML (this can take several minutes the first time)"))
        return decision;

    auto ran = Ran::onCpu;
    juce::String failure;

    try
    {
        ran = run (true, coreMLOutput, decision.coreMLSeconds);
    }
    catch (const std::exception& e)
    {
        failure = e.what();
    }

    if (ran == Ran::cancelled)
        return decision;

    decision.measured = true;
    const auto cpuTime = juce::String (decision.cpuSeconds, 1) + " s per chunk on the CPU";

    if (failure.isNotEmpty())
    {
        decision.note = "Core ML failed (" + failure + "); staying on the CPU, " + cpuTime;
    }
    else if (ran == Ran::onCpu)
    {
        decision.note = "Core ML could not load this model; staying on the CPU, " + cpuTime;
    }
    else
    {
        double signalPower = 0.0, errorPower = 0.0;
        for (size_t s = 0; s < cpuOutput.size() && s < coreMLOutput.size(); ++s)
            for (int ch = 0; ch < 2; ++ch)
            {
                const float* a = cpuOutput[s].getReadPointer (ch);
                const float* b = coreMLOutput[s].getReadPointer (ch);
                for (int n = 0; n < valid; ++n)
                {
                    signalPower += (double) a[n] * a[n];
                    errorPower += (double) (a[n] - b[n]) * (a[n] - b[n]);
                }
            }

        decision.agreementDb = errorPower <= 0.0 ? 200.0
                             : (signalPower <= 0.0 ? 0.0 : 10.0 * std::log10 (signalPower / errorPower));

        const bool agrees = decision.agreementDb >= 40.0;
        const bool faster = decision.coreMLSeconds <= 0.85 * decision.cpuSeconds;
        decision.useCoreML = agrees && faster;

        decision.note = juce::String (decision.coreMLSeconds, 1) + " s per chunk on Core ML, " + cpuTime
                      + ", outputs agree to " + juce::String (juce::roundToInt (decision.agreementDb)) + " dB: "
                      + (decision.useCoreML ? "using Core ML"
                                            : (agrees ? "staying on the CPU" : "Core ML's output is not accurate enough, staying on the CPU"));
    }

    remember();
    return decision;
   #endif
}

bool separateFileToFolder (const juce::File& source, const juce::File& outDir, const Pipeline& pipeline,
                           const SeparationSettings& settings,
                           const std::function<bool (double, const juce::String&)>& progress,
                           juce::String& error, juce::StringArray* summary, juce::File baseDir)
{
    error.clear();

    Tracker tracker;
    tracker.callback = progress;

    const bool hasExtras = ! pipeline.extras.empty();
    if (! hasExtras)
        baseDir = outDir;
    else if (baseDir == juce::File())
        baseDir = outDir.getSiblingFile (outDir.getFileName() + ".six-stems");

    std::vector<ModelSpec> models { pipeline.base };
    models.insert (models.end(), pipeline.extras.begin(), pipeline.extras.end());

    for (auto& model : models)
        if (! model.localFile().existsAsFile())
        {
            error = "Model file not found: " + model.localFile().getFullPathName();
            return false;
        }

    try
    {
        // Is the six-stem result already there from an earlier run?
        bool baseReady = false;
        juce::int64 numSamples = 0;

        if (hasExtras && baseDir.getChildFile ("stems.json").existsAsFile())
        {
            juce::String ignored;
            if (const auto existing = StemSet::load (baseDir, ignored); existing != nullptr && existing->modelId == pipeline.base.id)
            {
                baseReady = true;
                numSamples = existing->numSamples;
            }
        }

        juce::AudioBuffer<float> mix;

        if (! baseReady)
        {
            if (! tracker.report ("Reading " + source.getFileName()))
                return false;

            if (! loadAudioFile (source, pipeline.base.sampleRate, mix, error))
                return false;

            numSamples = mix.getNumSamples();
        }

        // Count the work, in chunks, so progress runs smoothly across all the models.
        const auto countOptions = makeOptions (settings, false, false);
        const auto baseChunks = baseReady ? 0 : Separator::countChunks (pipeline.base, countOptions, numSamples);
        tracker.chunksTotal = baseChunks;

        for (auto& extra : pipeline.extras)
            tracker.chunksTotal += Separator::countChunks (extra, countOptions,
                                                           (juce::int64) ((double) numSamples * extra.sampleRate / pipeline.base.sampleRate));

        if (! baseReady && ! runBase (source, mix, baseDir, pipeline.base, settings, tracker, baseChunks, error, summary))
            return false;

        mix.setSize (0, 0);     // not needed any more

        if (hasExtras && ! runExtras (baseDir, outDir, pipeline, settings, tracker, error, summary))
            return false;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }

    tracker.chunksDone = tracker.chunksTotal;
    tracker.report ("Done");
    return true;
}

} // namespace schwan
