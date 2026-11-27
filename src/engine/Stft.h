#pragma once

#include <juce_dsp/juce_dsp.h>
#include <vector>

namespace schwan
{

/** Fixed-size STFT and inverse that match torch.stft / torch.istft with
    center=True, pad_mode="reflect", a periodic Hann window and no normalisation.

    Spectra are stored bin-major: value (bin f, frame t) lives at [f * frames + t],
    which is the layout the separation networks use.
*/
class Stft
{
public:
    Stft (int fftSizeIn, int hopIn, int framesIn)
        : fftSize (fftSizeIn), hop (hopIn), frames (framesIn),
          fft (juce::roundToInt (std::log2 ((double) fftSizeIn))),
          window ((size_t) fftSizeIn),
          scratch ((size_t) fftSizeIn * 2),
          ola ((size_t) (fftSizeIn + hopIn * (framesIn - 1))),
          envelope (ola.size(), 0.0f)
    {
        jassert (juce::isPowerOfTwo (fftSize));

        for (int n = 0; n < fftSize; ++n)
            window[(size_t) n] = 0.5f - 0.5f * std::cos (juce::MathConstants<float>::twoPi * (float) n / (float) fftSize);

        for (int t = 0; t < frames; ++t)
            for (int n = 0; n < fftSize; ++n)
                envelope[(size_t) (t * hop + n)] += window[(size_t) n] * window[(size_t) n];
    }

    int numBins() const noexcept          { return fftSize / 2 + 1; }
    int numFrames() const noexcept        { return frames; }

    /** Length of the signal inverse() returns. */
    int inverseLength() const noexcept    { return hop * (frames - 1); }

    /** x holds numSamples samples; re and im each receive bins * frames values. */
    void forward (const float* x, int numSamples, float* re, float* im)
    {
        const int half = fftSize / 2;
        const int bins = numBins();

        for (int t = 0; t < frames; ++t)
        {
            const int start = t * hop - half;

            for (int n = 0; n < fftSize; ++n)
            {
                int i = start + n;
                if (i < 0)                 i = -i;
                else if (i >= numSamples)  i = 2 * (numSamples - 1) - i;

                scratch[(size_t) n] = (i >= 0 && i < numSamples ? x[i] : 0.0f) * window[(size_t) n];
            }

            std::fill (scratch.begin() + fftSize, scratch.end(), 0.0f);
            fft.performRealOnlyForwardTransform (scratch.data(), true);

            for (int f = 0; f < bins; ++f)
            {
                re[(size_t) f * (size_t) frames + (size_t) t] = scratch[(size_t) (2 * f)];
                im[(size_t) f * (size_t) frames + (size_t) t] = scratch[(size_t) (2 * f + 1)];
            }
        }
    }

    /** re and im are bins * frames values; out receives inverseLength() samples. */
    void inverse (const float* re, const float* im, float* out)
    {
        const int half = fftSize / 2;
        const int bins = numBins();

        std::fill (ola.begin(), ola.end(), 0.0f);

        for (int t = 0; t < frames; ++t)
        {
            for (int f = 0; f < bins; ++f)
            {
                scratch[(size_t) (2 * f)]     = re[(size_t) f * (size_t) frames + (size_t) t];
                scratch[(size_t) (2 * f + 1)] = im[(size_t) f * (size_t) frames + (size_t) t];
            }

            // DC and Nyquist are purely real for a real signal.
            scratch[1] = 0.0f;
            scratch[(size_t) (2 * half + 1)] = 0.0f;
            std::fill (scratch.begin() + 2 * bins, scratch.end(), 0.0f);

            fft.performRealOnlyInverseTransform (scratch.data());

            float* dest = ola.data() + (size_t) (t * hop);
            for (int n = 0; n < fftSize; ++n)
                dest[n] += scratch[(size_t) n] * window[(size_t) n];
        }

        const int length = inverseLength();
        for (int n = 0; n < length; ++n)
        {
            const float e = envelope[(size_t) (n + half)];
            out[n] = e > 1.0e-8f ? ola[(size_t) (n + half)] / e : 0.0f;
        }
    }

private:
    const int fftSize, hop, frames;
    juce::dsp::FFT fft;
    std::vector<float> window, scratch, ola, envelope;
};

} // namespace schwan
