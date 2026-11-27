#pragma once

#include <juce_core/juce_core.h>
#include <cstring>
#include <memory>
#include <vector>

namespace schwan
{

/** A finished separation on disk: one 32-bit float stereo WAV per stem plus stems.json.
    The audio is memory-mapped, so the audio thread can read it without touching the heap. */
class StemSet
{
public:
    struct Stem
    {
        juce::String name;      // "vocals", "drums", ...
        juce::File file;
        float rms = 0.0f, peak = 0.0f;
        bool silent = false;

        std::unique_ptr<juce::MemoryMappedFile> map;
        const char* data = nullptr;     // interleaved little-endian float32, 2 channels
        juce::int64 numFrames = 0;

        std::vector<float> overview;    // peak per slice, for drawing

        /** Sample at `frame` on channel 0 or 1; out-of-range frames are silent. */
        float sample (juce::int64 frame, int channel) const noexcept
        {
            if (frame < 0 || frame >= numFrames)
                return 0.0f;

            float value;
            std::memcpy (&value, data + (frame * 2 + channel) * (juce::int64) sizeof (float), sizeof (float));
            return value;
        }
    };

    static constexpr int overviewSize = 1200;

    juce::File directory;
    juce::String sourcePath, sourceName, modelId;
    double sampleRate = 44100.0;
    juce::int64 numSamples = 0;
    std::vector<Stem> stems;            // in display order

    double lengthInSeconds() const noexcept   { return sampleRate > 0.0 ? (double) numSamples / sampleRate : 0.0; }

    juce::StringArray filePaths() const
    {
        juce::StringArray paths;
        for (auto& s : stems)
            paths.add (s.file.getFullPathName());
        return paths;
    }

    /** Opens a cache folder. Returns nullptr and fills `error` if it is missing or incomplete. */
    static std::shared_ptr<StemSet> load (const juce::File& directory, juce::String& error);

    /** Describes one stem while a separation is being written. */
    struct StemRecord
    {
        juce::String name, fileName;
        float rms = 0.0f, peak = 0.0f;
        bool silent = false;
    };

    static bool writeIndex (const juce::File& directory, const juce::String& sourcePath, const juce::String& sourceName,
                            const juce::String& modelId, double sampleRate, juce::int64 numSamples,
                            const std::vector<StemRecord>& records);
};

} // namespace schwan
