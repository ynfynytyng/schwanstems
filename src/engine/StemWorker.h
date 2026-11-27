#pragma once

#include "ModelSpec.h"
#include "Separator.h"
#include "StemSet.h"

#include <atomic>
#include <functional>

namespace schwan
{

/** Where the stems for this file / model / settings combination are cached. */
juce::File cacheFolderFor (const juce::File& source, const ModelSpec& model, const Separator::Options& options);

/** Separates `source` into `outDir` (one WAV per stem plus stems.json).

    `progress` gets 0..1 and a short description; return false from it to cancel.
    Returns true on success. On failure `error` says why; if it is empty the run was cancelled. */
bool separateFileToFolder (const juce::File& source, const juce::File& outDir, const ModelSpec& model,
                           const juce::File& modelFile, const Separator::Options& options,
                           const std::function<bool (double, const juce::String&)>& progress,
                           juce::String& error, juce::String* backendUsed = nullptr);

/** Background thread that separates a file (or reopens a cached result) for the plugin. */
class StemWorker : private juce::Thread
{
public:
    enum class State { idle, working, done, failed, cancelled };

    struct Status
    {
        State state = State::idle;
        juce::String message;
        double progress = 0.0;
    };

    StemWorker();
    ~StemWorker() override;

    void separate (const juce::File& source, const ModelSpec& model, const Separator::Options& options);
    void loadCached (const juce::File& directory);
    void cancel();

    bool isBusy() const                 { return isThreadRunning(); }
    Status getStatus() const;

    /** Both are called on the worker thread. */
    std::function<void (std::shared_ptr<StemSet>)> onStemsReady;
    std::function<void()> onStatusChanged;

private:
    void run() override;
    void setStatus (State, const juce::String& message, double progress);

    juce::File source, cachedDirectory;
    ModelSpec model;
    Separator::Options options;

    StopToken stopToken;

    mutable juce::CriticalSection statusLock;
    Status status;
};

/** Downloads a model file into the models folder. */
class ModelDownloader : private juce::Thread
{
public:
    enum class State { idle, downloading, done, failed };

    ModelDownloader();
    ~ModelDownloader() override;

    void start (const ModelSpec& model);
    void cancel();

    State getState() const              { return state.load(); }
    double getProgress() const          { return progress.load(); }
    juce::String getError() const;

    std::function<void()> onStateChanged;   // called on the download thread

private:
    void run() override;
    void finish (State, const juce::String& error);

    ModelSpec model;
    std::atomic<State> state { State::idle };
    std::atomic<double> progress { 0.0 };
    mutable juce::CriticalSection errorLock;
    juce::String errorMessage;
};

} // namespace schwan
