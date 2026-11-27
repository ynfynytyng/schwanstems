#pragma once

#include "Separation.h"

#include <atomic>
#include <functional>

namespace schwan
{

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

    void separate (const juce::File& source, const Pipeline& pipeline, const SeparationSettings& settings);
    void loadCached (const juce::File& directory);
    void cancel();

    bool isBusy() const                 { return isThreadRunning(); }
    Status getStatus() const;

    /** After a run that was adding extra stems: the folder holding the finished six stems, if
        that part completed. Lets a cancelled run still show something. */
    juce::File finishedSixStemFolder() const;

    /** Both are called on the worker thread. */
    std::function<void (std::shared_ptr<StemSet>)> onStemsReady;
    std::function<void()> onStatusChanged;

private:
    void run() override;
    void setStatus (State, const juce::String& message, double progress);

    juce::File source, cachedDirectory;
    Pipeline pipeline;
    SeparationSettings settings;

    StopToken stopToken;

    mutable juce::CriticalSection statusLock;
    Status status;
    juce::File sixStemDirectory;
};

/** Copies a model file the user supplied into the models folder, if it is one the plugin knows
    (recognised by its file name). `message` says what was installed, or why not. */
bool installModelFile (const juce::File& file, juce::String& message);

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
