#include "StemWorker.h"

#include <juce_cryptography/juce_cryptography.h>

namespace schwan
{

//==============================================================================
StemWorker::StemWorker() : juce::Thread ("SchwanStems worker") {}

StemWorker::~StemWorker()
{
    cancel();
}

void StemWorker::separate (const juce::File& sourceFile, const Pipeline& pipelineToUse, const SeparationSettings& settingsToUse)
{
    cancel();
    source = sourceFile;
    cachedDirectory = juce::File();
    pipeline = pipelineToUse;
    settings = settingsToUse;
    settings.stopToken = &stopToken;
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

juce::File StemWorker::finishedSixStemFolder() const
{
    const juce::ScopedLock lock (statusLock);
    return sixStemDirectory.getChildFile ("stems.json").existsAsFile() ? sixStemDirectory : juce::File();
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
        directory = cacheFolderFor (source, pipeline, settings);

        if (! directory.getChildFile ("stems.json").existsAsFile())
        {
            if (! pipeline.base.isInstalled())
            {
                setStatus (State::failed, "The separation model is not installed yet.", 0.0);
                return;
            }

            const auto progress = [this] (double p, const juce::String& text)
            {
                setStatus (State::working, text, p);
                return ! threadShouldExit() && ! stopToken.stopRequested();
            };

            // The six-stem result has its own cache folder, so it is reused when the extra
            // stems are added later, and survives if they are cancelled part-way.
            Pipeline baseOnly;
            baseOnly.base = pipeline.base;
            const auto baseDirectory = cacheFolderFor (source, baseOnly, settings);

            {
                const juce::ScopedLock lock (statusLock);
                sixStemDirectory = baseDirectory != directory ? baseDirectory : juce::File();
            }

            if (! separateFileToFolder (source, directory, pipeline, settings, progress, error, nullptr, baseDirectory))
            {
                if (error.isNotEmpty())
                {
                    setStatus (State::failed, error, 0.0);
                    return;
                }

                setStatus (State::cancelled, "Cancelled", 0.0);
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
bool installModelFile (const juce::File& file, juce::String& message)
{
    std::vector<ModelSpec> known { ModelSpec::bsRoformerSw6() };
    for (auto& extra : Pipeline::knownExtras())
        known.push_back (extra);

    for (auto& model : known)
    {
        // A model can come as either of two files (see ModelSpec::preferredFileName).
        juce::String installedName;
        for (auto& name : { model.fileName, model.preferredFileName })
            if (name.isNotEmpty() && file.getFileName().equalsIgnoreCase (name))
                installedName = name;

        if (installedName.isEmpty())
            continue;

        if (file.getSize() < 1024 * 1024)
        {
            message = file.getFileName() + " is too small to be a model file. Was the download interrupted?";
            return false;
        }

        const auto target = modelsDirectory().getChildFile (installedName);
        const auto partial = target.getSiblingFile (target.getFileName() + ".copying");

        if (file == target)
        {
            message = model.displayName + " is already installed.";
            return true;
        }

        if (! target.getParentDirectory().createDirectory() || ! file.copyFileTo (partial)
            || ! (target.deleteFile() || ! target.exists()) || ! partial.moveFileTo (target))
        {
            partial.deleteFile();
            message = "Could not copy " + file.getFileName() + " into " + target.getParentDirectory().getFullPathName();
            return false;
        }

        message = "Installed " + model.displayName + ".";
        return true;
    }

    message = file.getFileName() + " is not a model file this plugin knows.";
    return false;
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
