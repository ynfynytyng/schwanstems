#pragma once

#include <juce_core/juce_core.h>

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
    juce::String url;
    juce::String sha256;            // lower-case hex; empty skips the check
    juce::int64 downloadBytes = 0;  // approximate, for the UI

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
