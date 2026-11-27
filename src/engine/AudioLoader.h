#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <functional>
#include <vector>

namespace schwan
{

/** Longest file the plugin will take on, in seconds. */
constexpr double maxSourceSeconds = 30.0 * 60.0;

/** Band-limited resampling with a windowed-sinc kernel. `ratio` is input rate / output rate.
    Output sample n sits exactly at input position n * ratio, so nothing shifts in time, and when
    going down in rate the kernel also removes what would otherwise alias. */
inline void resampleSinc (const float* in, int inLength, float* out, int outLength, double ratio)
{
    constexpr int zeros = 32;           // zero crossings either side of the centre
    constexpr int resolution = 512;     // table entries per zero crossing

    static const std::vector<float> table = []
    {
        const auto bessel0 = [] (double x)
        {
            double sum = 1.0, term = 1.0;
            for (int k = 1; k < 40; ++k)
            {
                term *= (x / (2.0 * k)) * (x / (2.0 * k));
                sum += term;
            }
            return sum;
        };

        const double beta = 9.0;
        std::vector<float> t ((size_t) (zeros * resolution + 2), 0.0f);

        for (int i = 0; i <= zeros * resolution; ++i)
        {
            const double u = (double) i / resolution;
            const double sinc = i == 0 ? 1.0 : std::sin (juce::MathConstants<double>::pi * u) / (juce::MathConstants<double>::pi * u);
            const double r = u / zeros;
            t[(size_t) i] = (float) (sinc * bessel0 (beta * std::sqrt (juce::jmax (0.0, 1.0 - r * r))) / bessel0 (beta));
        }

        return t;
    }();

    const double cutoff = ratio > 1.0 ? 0.95 / ratio : 1.0;     // relative to the input's Nyquist
    const double halfWidth = zeros / cutoff;                    // in input samples

    for (int n = 0; n < outLength; ++n)
    {
        const double position = (double) n * ratio;
        const int first = juce::jmax (0, (int) std::ceil (position - halfWidth));
        const int last  = juce::jmin (inLength - 1, (int) std::floor (position + halfWidth));
        double sum = 0.0;

        for (int k = first; k <= last; ++k)
        {
            const double u = std::abs (position - k) * cutoff * resolution;
            const int index = (int) u;
            const float frac = (float) (u - index);
            sum += in[k] * (table[(size_t) index] + frac * (table[(size_t) index + 1] - table[(size_t) index]));
        }

        out[n] = (float) (sum * cutoff);
    }
}

/** Reads an audio file as stereo at `targetRate`. Mono is doubled, extra channels are dropped.
    Returns false and fills `error` on failure. */
inline bool loadAudioFile (const juce::File& file, double targetRate, juce::AudioBuffer<float>& out, juce::String& error)
{
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();

    std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (file));
    if (reader == nullptr)
    {
        error = "Could not read " + file.getFileName() + " (unsupported or damaged audio file).";
        return false;
    }

    if (reader->lengthInSamples <= 0 || reader->sampleRate <= 0.0)
    {
        error = file.getFileName() + " is empty.";
        return false;
    }

    if ((double) reader->lengthInSamples / reader->sampleRate > maxSourceSeconds)
    {
        error = file.getFileName() + " is longer than 30 minutes.";
        return false;
    }

    const int sourceLength = (int) reader->lengthInSamples;
    juce::AudioBuffer<float> source (2, sourceLength);
    reader->read (&source, 0, sourceLength, 0, true, true);   // a mono file fills both channels

    const double ratio = reader->sampleRate / targetRate;
    if (std::abs (ratio - 1.0) < 1.0e-9)
    {
        out = std::move (source);
        return true;
    }

    const int outLength = juce::jmax (1, (int) std::floor ((double) sourceLength / ratio));
    out.setSize (2, outLength);

    for (int ch = 0; ch < 2; ++ch)
        resampleSinc (source.getReadPointer (ch), sourceLength, out.getWritePointer (ch), outLength, ratio);

    return true;
}

} // namespace schwan
