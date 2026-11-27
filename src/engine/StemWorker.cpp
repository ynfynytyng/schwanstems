#include "StemWorker.h"
#include "AudioLoader.h"

#include <juce_cryptography/juce_cryptography.h>

namespace schwan
{

juce::File cacheFolderFor (const juce::File& source, const ModelSpec& model, const Separator::Options& options)
{
    const auto contentHash = juce::MD5 (source).toHexString();
    const auto settings = contentHash + "|" + model.id + "|" + juce::String (options.stepFraction, 4)
                        + "|" + juce::String ((int) options.exactSum);
    const auto key = juce::MD5 (settings.toUTF8()).toHexString().substring (0, 12);
    const auto name = juce::File::createLegalFileName (source.getFileNameWithoutExtension()).substring (0, 60);

    return cacheDirectory().getChildFile (name + "-" + key);
}

static juce::String formatRemaining (double seconds)
{
    if (seconds < 60.0)
        return "less than a minute left";

    const int minutes = juce::roundToInt (seconds / 60.0);
    return "about " + juce::String (minutes) + (minutes == 1 ? " minute left" : " minutes left");
}

bool separateFileToFolder (const juce::File& source, const juce::File& outDir, const ModelSpec& model,
                           const juce::File& modelFile, const Separator::Options& options,
                           const std::function<bool (double, const juce::String&)>& progress,
                           juce::String& error, juce::String* backendUsed)
{
    error.clear();
    const auto report = [&] (double p, const juce::String& text) { return progress == nullptr || progress (p, text); };

    if (! report (0.0, "Reading " + source.getFileName()))
        return false;

    juce::AudioBuffer<float> mix;
    if (! loadAudioFile (source, model.sampleRate, mix, error))
        return false;

    if (! report (0.0, "Loading the model"))
        return false;

    const auto partial = outDir.getSiblingFile (outDir.getFileName() + ".partial");
    partial.deleteRecursively();

    if (! partial.createDirectory())
    {
        error = "Could not create " + partial.getFullPathName();
        return false;
    }

    struct Cleanup
    {
        juce::File dir;
        bool keep = false;
        ~Cleanup() { if (! keep) dir.deleteRecursively(); }
    } cleanup { partial };

    try
    {
        Separator separator (model, modelFile, options);
        if (backendUsed != nullptr)
            *backendUsed = separator.getBackendDescription();

        const auto order = sortedStemIndices (model.stems);
        const auto songName = source.getFileNameWithoutExtension();
        const int numStems = model.stems.size();

        std::vector<std::unique_ptr<juce::AudioFormatWriter>> writers ((size_t) numStems);
        std::vector<StemSet::StemRecord> records ((size_t) numStems);
        std::vector<double> sumSquares ((size_t) numStems, 0.0);

        juce::WavAudioFormat wav;
        const auto writerOptions = juce::AudioFormatWriterOptions()
                                       .withSampleRate (model.sampleRate)
                                       .withNumChannels (2)
                                       .withBitsPerSample (32)
                                       .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint);

        for (int s = 0; s < numStems; ++s)
        {
            auto& record = records[(size_t) s];
            record.name = model.stems[s];
            record.fileName = juce::File::createLegalFileName (songName + " (" + prettyStemName (record.name) + ").wav");

            std::unique_ptr<juce::OutputStream> stream = partial.getChildFile (record.fileName).createOutputStream();
            if (stream != nullptr)
                writers[(size_t) s] = wav.createWriterFor (stream, writerOptions);

            if (writers[(size_t) s] == nullptr)
            {
                error = "Could not write to " + partial.getFullPathName();
                return false;
            }
        }

        const auto startTime = juce::Time::getMillisecondCounterHiRes();
        bool writeFailed = false;

        const auto sink = [&] (juce::int64, const std::vector<juce::AudioBuffer<float>>& stems, int numSamples)
        {
            for (int s = 0; s < numStems; ++s)
            {
                const auto& buffer = stems[(size_t) s];
                if (! writers[(size_t) s]->writeFromAudioSampleBuffer (buffer, 0, numSamples))
                    writeFailed = true;

                auto& record = records[(size_t) s];
                for (int ch = 0; ch < 2; ++ch)
                {
                    const float* data = buffer.getReadPointer (ch);
                    for (int n = 0; n < numSamples; ++n)
                    {
                        sumSquares[(size_t) s] += (double) data[n] * (double) data[n];
                        record.peak = juce::jmax (record.peak, std::abs (data[n]));
                    }
                }
            }
        };

        const auto onProgress = [&] (double p)
        {
            if (writeFailed)
                return false;

            juce::String text = "Separating";
            const auto elapsed = (juce::Time::getMillisecondCounterHiRes() - startTime) / 1000.0;
            if (p > 0.02 && elapsed > 3.0)
                text << " - " << formatRemaining (elapsed * (1.0 - p) / p);

            return report (p, text);
        };

        if (! separator.process (mix, sink, onProgress))
        {
            if (writeFailed)
                error = "Ran out of disk space (or lost access) while writing stems to " + partial.getFullPathName();
            return false;
        }

        writers.clear();    // flush and close the files

        const double totalValues = 2.0 * (double) mix.getNumSamples();
        for (int s = 0; s < numStems; ++s)
        {
            auto& record = records[(size_t) s];
            record.rms = (float) std::sqrt (sumSquares[(size_t) s] / juce::jmax (1.0, totalValues));
            record.silent = record.rms < 0.001f;    // quieter than -60 dBFS overall: nothing there
        }

        std::vector<StemSet::StemRecord> ordered;
        for (int index : order)
            ordered.push_back (records[(size_t) index]);

        if (! StemSet::writeIndex (partial, source.getFullPathName(), songName, model.id, model.sampleRate,
                                   (juce::int64) mix.getNumSamples(), ordered))
        {
            error = "Could not write the stem index in " + partial.getFullPathName();
            return false;
        }
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }

    outDir.deleteRecursively();
    if (! partial.moveFileTo (outDir))
    {
        error = "Could not move the finished stems to " + outDir.getFullPathName();
        return false;
    }

    cleanup.keep = true;
    report (1.0, "Done");
    return true;
}

//==============================================================================
StemWorker::StemWorker() : juce::Thread ("SchwanStems worker") {}

StemWorker::~StemWorker()
{
    cancel();
}

void StemWorker::separate (const juce::File& sourceFile, const ModelSpec& modelToUse, const Separator::Options& optionsToUse)
{
    cancel();
    source = sourceFile;
    cachedDirectory = juce::File();
    model = modelToUse;
    options = optionsToUse;
    options.stopToken = &stopToken;
    stopToken.reset();
    setStatus (State::working, "Starting", 0.0);
    startThread (juce::Thread::Priority::low);
}

void StemWorker::loadCached (const juce::File& directory)
{
    cancel();
    source = juce::File();
    cachedDirectory = directory;
    stopToken.reset();
    setStatus (State::working, "Opening stems", 0.0);
    startThread (juce::Thread::Priority::low);
}

void StemWorker::cancel()
{
    // Interrupts the network if it is mid-chunk. Loading the model cannot be interrupted,
    // so still allow plenty of time.
    stopToken.requestStop();
    stopThread (60000);
}

StemWorker::Status StemWorker::getStatus() const
{
    const juce::ScopedLock lock (statusLock);
    return status;
}

void StemWorker::setStatus (State state, const juce::String& message, double progress)
{
    {
        const juce::ScopedLock lock (statusLock);
        status.state = state;
        status.message = message;
        status.progress = progress;
    }

    if (onStatusChanged != nullptr)
        onStatusChanged();
}

void StemWorker::run()
{
    juce::String error;
    auto directory = cachedDirectory;

    if (directory == juce::File())
    {
        if (! source.existsAsFile())
        {
            setStatus (State::failed, "File not found: " + source.getFullPathName(), 0.0);
            return;
        }

        setStatus (State::working, "Reading " + source.getFileName(), 0.0);
        directory = cacheFolderFor (source, model, options);

        if (! directory.getChildFile ("stems.json").existsAsFile())
        {
            if (! model.isInstalled())
            {
                setStatus (State::failed, "The separation model is not installed yet.", 0.0);
                return;
            }

            const auto progress = [this] (double p, const juce::String& text)
            {
                setStatus (State::working, text, p);
                return ! threadShouldExit() && ! stopToken.stopRequested();
            };

            if (! separateFileToFolder (source, directory, model, model.localFile(), options, progress, error))
            {
                if (error.isEmpty())
                    setStatus (State::cancelled, "Cancelled", 0.0);
                else
                    setStatus (State::failed, error, 0.0);
                return;
            }
        }
    }

    if (threadShouldExit())
    {
        setStatus (State::cancelled, "Cancelled", 0.0);
        return;
    }

    setStatus (State::working, "Opening stems", 1.0);
    auto stems = StemSet::load (directory, error);

    if (stems == nullptr)
    {
        setStatus (State::failed, error, 0.0);
        return;
    }

    if (onStemsReady != nullptr)
        onStemsReady (stems);

    setStatus (State::done, {}, 1.0);
}

//==============================================================================
ModelDownloader::ModelDownloader() : juce::Thread ("SchwanStems model download") {}

ModelDownloader::~ModelDownloader()
{
    cancel();
}

void ModelDownloader::start (const ModelSpec& modelToGet)
{
    cancel();
    model = modelToGet;
    progress = 0.0;
    {
        const juce::ScopedLock lock (errorLock);
        errorMessage.clear();
    }
    state = State::downloading;
    startThread (juce::Thread::Priority::low);
}

void ModelDownloader::cancel()
{
    stopThread (20000);
}

juce::String ModelDownloader::getError() const
{
    const juce::ScopedLock lock (errorLock);
    return errorMessage;
}

void ModelDownloader::finish (State newState, const juce::String& error)
{
    {
        const juce::ScopedLock lock (errorLock);
        errorMessage = error;
    }

    state = newState;
    if (onStateChanged != nullptr)
        onStateChanged();
}

void ModelDownloader::run()
{
    const auto target = model.localFile();
    const auto partial = target.getSiblingFile (target.getFileName() + ".download");

    if (! target.getParentDirectory().createDirectory())
        return finish (State::failed, "Could not create " + target.getParentDirectory().getFullPathName());

    partial.deleteFile();

    int statusCode = 0;
    auto stream = juce::URL (model.url).createInputStream (
        juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inAddress)
            .withConnectionTimeoutMs (20000)
            .withNumRedirectsToFollow (8)
            .withStatusCode (&statusCode));

    if (stream == nullptr || statusCode >= 400)
        return finish (State::failed, "Could not reach the download server"
                                      + (statusCode != 0 ? " (HTTP " + juce::String (statusCode) + ")." : juce::String (". Check the internet connection.")));

    const auto totalLength = stream->getTotalLength();
    const auto expected = totalLength > 0 ? totalLength : model.downloadBytes;

    {
        juce::FileOutputStream out (partial);
        if (! out.openedOk())
            return finish (State::failed, "Could not write to " + partial.getFullPathName());

        juce::HeapBlock<char> block (1 << 16);
        juce::int64 received = 0;

        while (! stream->isExhausted())
        {
            if (threadShouldExit())
            {
                out.flush();
                partial.deleteFile();
                return finish (State::idle, {});
            }

            const int n = stream->read (block.getData(), 1 << 16);
            if (n < 0)
                break;
            if (n == 0)
                continue;

            if (! out.write (block.getData(), (size_t) n))
            {
                partial.deleteFile();
                return finish (State::failed, "Ran out of disk space while downloading the model.");
            }

            received += n;
            if (expected > 0)
                progress = juce::jlimit (0.0, 1.0, (double) received / (double) expected);
        }

        out.flush();

        if (received < 1024 * 1024 || (totalLength > 0 && received != totalLength))
        {
            partial.deleteFile();
            return finish (State::failed, "The download was interrupted. Try again.");
        }
    }

    if (model.sha256.isNotEmpty())
    {
        const auto actual = juce::SHA256 (partial).toHexString();
        if (! actual.equalsIgnoreCase (model.sha256))
        {
            partial.deleteFile();
            return finish (State::failed, "The downloaded model did not match its checksum and was discarded.");
        }
    }

    target.deleteFile();
    if (! partial.moveFileTo (target))
        return finish (State::failed, "Could not move the model into " + target.getParentDirectory().getFullPathName());

    progress = 1.0;
    finish (State::done, {});
}

} // namespace schwan
