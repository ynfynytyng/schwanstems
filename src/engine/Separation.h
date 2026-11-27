#pragma once

#include "ModelSpec.h"
#include "Separator.h"
#include "StemSet.h"

#include <functional>

namespace schwan
{

/** What runs the models. */
enum class Compute
{
    automatic,  // time the CPU against Core ML once per model, and use Core ML if it is faster and agrees
    cpu,
    coreML
};

struct SeparationSettings
{
    /** How far apart consecutive chunks start, as a fraction of a chunk. 0.5 is "Best", 0.75 "Fast". */
    double stepFraction = 0.5;

    /** Keep the stems adding up to the input exactly (see Separator::Options::exactSum). */
    bool exactSum = true;

    Compute compute = Compute::automatic;
    juce::String coreMLUnits { "CPUAndGPU" };

    /** Ignore a remembered CPU / Core ML result and measure again. */
    bool retestBackend = false;

    int numThreads = 0;
    bool useMemoryArena = true;
    bool verbose = false;

    /** Optional. Must outlive the call. */
    StopToken* stopToken = nullptr;
};

/** Where the stems for this file / pipeline / settings combination are cached. */
juce::File cacheFolderFor (const juce::File& source, const Pipeline& pipeline, const SeparationSettings& settings);

/** The outcome of timing a model on the CPU and on Core ML. */
struct BackendDecision
{
    bool useCoreML = false;
    bool measured = false;          // false: taken from an earlier run, or not applicable
    double cpuSeconds = 0.0;        // per chunk
    double coreMLSeconds = 0.0;     // per chunk
    double agreementDb = 0.0;       // how closely Core ML's output matched the CPU's
    juce::String note;              // one line for the log / UI
};

/** Decides between the CPU and Core ML for `model` by running one chunk of `signal` (stereo, at
    the model's sample rate) on both, the first time; the answer is remembered in backend.json in
    the app's data folder. Core ML is chosen only if its output matches the CPU's and it is
    clearly faster. `report` gets a status line and returns false to cancel. */
BackendDecision chooseBackend (const ModelSpec& model, const juce::AudioBuffer<float>& signal,
                               const SeparationSettings& settings,
                               const std::function<bool (const juce::String&)>& report);

/** Separates `source` into `outDir` (one WAV per stem plus stems.json).

    With extra models in the pipeline the six-stem result is produced first, in `baseDir`, and is
    complete and usable on its own; if it is already there it is reused. `baseDir` defaults to a
    folder next to `outDir`.

    `progress` gets 0..1 and a short description; return false from it to cancel.
    Returns true on success. On failure `error` says why; if it is empty the run was cancelled.
    `summary`, if given, receives a line per model saying what ran it. */
bool separateFileToFolder (const juce::File& source, const juce::File& outDir, const Pipeline& pipeline,
                           const SeparationSettings& settings,
                           const std::function<bool (double, const juce::String&)>& progress,
                           juce::String& error, juce::StringArray* summary = nullptr,
                           juce::File baseDir = {});

} // namespace schwan
