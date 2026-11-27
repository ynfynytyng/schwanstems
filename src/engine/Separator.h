#pragma once

#include "ModelSpec.h"
#include <juce_audio_basics/juce_audio_basics.h>
#include <atomic>
#include <functional>
#include <memory>

namespace schwan
{

/** Lets another thread interrupt a separation, even while the network is busy with a chunk. */
class StopToken
{
public:
    void requestStop()
    {
        stopped = true;
        const juce::ScopedLock guard (lock);
        if (interrupt != nullptr)
            interrupt();
    }

    bool stopRequested() const noexcept     { return stopped.load(); }
    void reset() noexcept                   { stopped = false; }

private:
    friend class Separator;
    std::atomic<bool> stopped { false };
    juce::CriticalSection lock;
    std::function<void()> interrupt;
};

/** Runs a separation model over a whole stereo signal in overlapping chunks. */
class Separator
{
public:
    struct Options
    {
        /** Consecutive chunks start chunk / overlap apart. 2 = each sample is covered twice (best),
            4/3 would be a 25% overlap. Stored as a step fraction to keep it simple. */
        double stepFraction = 0.5;

        /** Fold whatever the network left out (mix minus the sum of the stems) into "other",
            so the stems always add back up to the input exactly. */
        bool exactSum = true;

        /** Run the model through Apple's Core ML instead of on the CPU. Falls back to the CPU if
            Core ML cannot load it; isUsingCoreML() says which one it ended up on. */
        bool useCoreML = false;

        /** Which hardware Core ML may use: "CPUAndGPU", "ALL" (adds the Neural Engine),
            "CPUAndNeuralEngine" or "CPUOnly". */
        juce::String coreMLUnits { "CPUAndGPU" };

        /** A chunk with nothing in it produces silence without running the network. */
        bool skipSilentChunks = true;

        /** Print ONNX Runtime's own log (which parts of the model each backend took, and so on). */
        bool verbose = false;

        /** 0 picks a sensible number for the machine. */
        int numThreads = 0;

        /** ONNX Runtime keeps freed memory for reuse, which is faster but holds on to more of it.
            Turn off to trade some speed for a smaller footprint. */
        bool useMemoryArena = true;

        /** Optional. Must outlive the Separator. */
        StopToken* stopToken = nullptr;
    };

    /** Throws std::runtime_error with a readable message if the model cannot be loaded. */
    Separator (const ModelSpec& spec, const juce::File& modelFile, const Options& options);
    ~Separator();

    const ModelSpec& getSpec() const noexcept;

    /** Which backend ended up running the model, e.g. "CPU (7 threads)". */
    juce::String getBackendDescription() const;
    bool isUsingCoreML() const noexcept;

    /** How many chunks process() will run for a signal of this length. */
    static juce::int64 countChunks (const ModelSpec& spec, const Options& options, juce::int64 numSamples);

    /** Peak level below which a chunk counts as silent. */
    static constexpr float silenceThreshold = 1.0e-4f;

    /** Receives finished audio in order. `stems` has one stereo buffer per model stem, each
        holding `numSamples` samples that start at `startSample` in the input. */
    using Sink = std::function<void (juce::int64 startSample, const std::vector<juce::AudioBuffer<float>>& stems, int numSamples)>;

    /** Called with 0..1; return false to cancel. */
    using Progress = std::function<bool (double)>;

    /** `mix` must be stereo at the model's sample rate. Returns false if cancelled or stopped.
        Throws std::runtime_error if inference fails. */
    bool process (const juce::AudioBuffer<float>& mix, const Sink& sink, const Progress& progress);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace schwan
