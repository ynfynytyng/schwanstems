#pragma once

#include <juce_core/juce_core.h>
#include <vector>

namespace schwan
{

/** Describes a separation model: where to get it, how to feed it, and what comes out.

    Every model here follows the same contract: the host computes the STFT of a fixed-length
    stereo chunk, the network returns one masked spectrogram per stem, and the host does the
    inverse STFT and the overlap-add between chunks.

      inputs   spec_real, spec_imag           float32 [1, 2, bins, frames]
      outputs  out_spec_real, out_spec_imag   float32 [1, stems, 2, bins, frames]
*/
struct ModelSpec
{
    juce::String id;
    juce::String displayName;
    juce::String fileName;
    juce::String url;               // empty: not downloadable, the file has to be installed by hand
    juce::String sha256;            // lower-case hex; empty skips the check
    juce::int64 downloadBytes = 0;  // approximate, for the UI
    juce::File fileOverride;        // use this file instead of the one in the models folder

    /** Another file for the same model, used in preference to `fileName` when it is installed.
        For the six-stem model this is the project's own conversion, which Core ML can run. */
    juce::String preferredFileName;

    double sampleRate = 44100.0;
    int fftSize = 2048;
    int hop = 512;
    int chunkSamples = 176400;

    juce::StringArray stems;        // in the order the network outputs them

    juce::String inputReal  { "spec_real" };
    juce::String inputImag  { "spec_imag" };
    juce::String outputReal { "out_spec_real" };
    juce::String outputImag { "out_spec_imag" };

    int numBins() const noexcept     { return fftSize / 2 + 1; }
    int numFrames() const noexcept   { return 1 + chunkSamples / hop; }

    /** Samples the inverse STFT can reconstruct from one chunk. */
    int validSamples() const noexcept { return juce::jmin (chunkSamples, hop * (numFrames() - 1)); }

    juce::File localFile() const;
    bool isInstalled() const;

    /** BS-RoFormer "SW": vocals, drums, bass, guitar, piano, other. */
    static ModelSpec bsRoformerSw6();

    /** Single-stem models from the X-LANCE Music Source Restoration system. They are trained to
        pull one more instrument family out of what the six-stem model calls "other". */
    static ModelSpec synth();
    static ModelSpec orchestral();
};

/** A base model, plus extra single-stem models that are run, in order, on whatever is left in
    the base model's "other" stem. Each extra stem is taken out of "other", so the stems still
    add up to the input. */
struct Pipeline
{
    ModelSpec base;
    std::vector<ModelSpec> extras;

    /** Identifies the combination, e.g. "bs-roformer-sw-6+xlance-synth". */
    juce::String id() const;

    /** Every stem the pipeline produces: the base model's, then one per extra. */
    juce::StringArray stemNames() const;

    /** The built-in six-stem model, plus the extra models that are installed if `wantExtras`. */
    static Pipeline standard (bool wantExtras);

    /** Every extra model the plugin knows about, installed or not. */
    static std::vector<ModelSpec> knownExtras();
};

/** ~/Library/Application Support/SchwanStems on macOS. */
juce::File appDataDirectory();
juce::File modelsDirectory();
juce::File cacheDirectory();

/** The order stems are shown and routed in, whatever order the network uses. */
const juce::StringArray& preferredStemOrder();

/** Indices into `modelStems`, sorted into the preferred order (unknown names last). */
juce::Array<int> sortedStemIndices (const juce::StringArray& modelStems);

juce::String prettyStemName (const juce::String& stem);

} // namespace schwan
