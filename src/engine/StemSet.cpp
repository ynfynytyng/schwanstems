#include "StemSet.h"

namespace schwan
{

namespace
{
    juce::uint32 readU32 (const char* p) noexcept   { juce::uint32 v; std::memcpy (&v, p, 4); return juce::ByteOrder::swapIfBigEndian (v); }
    juce::uint16 readU16 (const char* p) noexcept   { juce::uint16 v; std::memcpy (&v, p, 2); return juce::ByteOrder::swapIfBigEndian (v); }

    /** Finds the sample data in a 32-bit float stereo WAV. */
    bool locateFloatStereoData (const char* base, size_t size, const char*& data, juce::int64& numFrames)
    {
        if (size < 12 || std::memcmp (base, "RIFF", 4) != 0 || std::memcmp (base + 8, "WAVE", 4) != 0)
            return false;

        bool formatOk = false;
        size_t pos = 12;

        while (pos + 8 <= size)
        {
            const char* chunk = base + pos;
            const size_t chunkSize = readU32 (chunk + 4);
            const size_t body = pos + 8;

            if (std::memcmp (chunk, "fmt ", 4) == 0 && body + 16 <= size)
            {
                const auto tag      = readU16 (base + body);
                const auto channels = readU16 (base + body + 2);
                const auto bits     = readU16 (base + body + 14);
                bool isFloat = (tag == 3);

                // WAVE_FORMAT_EXTENSIBLE keeps the real format in the sub-format GUID.
                if (tag == 0xfffe && chunkSize >= 26 && body + 26 <= size)
                    isFloat = (readU16 (base + body + 24) == 3);

                formatOk = isFloat && channels == 2 && bits == 32;
            }
            else if (std::memcmp (chunk, "data", 4) == 0)
            {
                if (! formatOk)
                    return false;

                const size_t available = juce::jmin (chunkSize, size - body);
                data = base + body;
                numFrames = (juce::int64) (available / (2 * sizeof (float)));
                return true;
            }

            pos = body + chunkSize + (chunkSize & 1);
        }

        return false;
    }
}

std::shared_ptr<StemSet> StemSet::load (const juce::File& directory, juce::String& error)
{
    const auto indexFile = directory.getChildFile ("stems.json");
    const auto json = juce::JSON::parse (indexFile);

    if (! json.isObject())
    {
        error = "No separated stems found in " + directory.getFullPathName();
        return nullptr;
    }

    auto set = std::make_shared<StemSet>();
    set->directory  = directory;
    set->sourcePath = json["source"].toString();
    set->sourceName = json["sourceName"].toString();
    set->modelId    = json["model"].toString();
    set->sampleRate = (double) json["sampleRate"];
    set->numSamples = (juce::int64) json["numSamples"];

    const auto* list = json["stems"].getArray();
    if (list == nullptr || list->isEmpty() || set->sampleRate <= 0.0)
    {
        error = "The stem index in " + directory.getFullPathName() + " is damaged.";
        return nullptr;
    }

    for (auto& entry : *list)
    {
        Stem stem;
        stem.name   = entry["name"].toString();
        stem.file   = directory.getChildFile (entry["file"].toString());
        stem.rms    = (float) (double) entry["rms"];
        stem.peak   = (float) (double) entry["peak"];
        stem.silent = (bool) entry["silent"];

        stem.map = std::make_unique<juce::MemoryMappedFile> (stem.file, juce::MemoryMappedFile::readOnly);

        if (stem.map->getData() == nullptr
            || ! locateFloatStereoData (static_cast<const char*> (stem.map->getData()), stem.map->getSize(), stem.data, stem.numFrames))
        {
            error = "Could not open the stem file " + stem.file.getFileName();
            return nullptr;
        }

        // Peak overview for the waveform display.
        stem.overview.assign ((size_t) overviewSize, 0.0f);
        if (stem.numFrames > 0)
        {
            for (int i = 0; i < overviewSize; ++i)
            {
                const auto from = stem.numFrames * i / overviewSize;
                const auto to   = juce::jmax (from + 1, stem.numFrames * (i + 1) / overviewSize);
                const auto stride = juce::jmax ((juce::int64) 1, (to - from) / 256);
                float peak = 0.0f;

                for (auto f = from; f < to; f += stride)
                    peak = juce::jmax (peak, std::abs (stem.sample (f, 0)), std::abs (stem.sample (f, 1)));

                stem.overview[(size_t) i] = peak;
            }
        }

        set->numSamples = juce::jmax (set->numSamples, stem.numFrames);
        set->stems.push_back (std::move (stem));
    }

    return set;
}

bool StemSet::writeIndex (const juce::File& directory, const juce::String& sourcePath, const juce::String& sourceName,
                          const juce::String& modelId, double sampleRate, juce::int64 numSamples,
                          const std::vector<StemRecord>& records)
{
    juce::Array<juce::var> list;

    for (auto& r : records)
    {
        auto* entry = new juce::DynamicObject();
        entry->setProperty ("name", r.name);
        entry->setProperty ("file", r.fileName);
        entry->setProperty ("rms", (double) r.rms);
        entry->setProperty ("peak", (double) r.peak);
        entry->setProperty ("silent", r.silent);
        list.add (juce::var (entry));
    }

    auto* root = new juce::DynamicObject();
    root->setProperty ("version", 1);
    root->setProperty ("source", sourcePath);
    root->setProperty ("sourceName", sourceName);
    root->setProperty ("model", modelId);
    root->setProperty ("sampleRate", sampleRate);
    root->setProperty ("numSamples", numSamples);
    root->setProperty ("stems", list);

    return directory.getChildFile ("stems.json").replaceWithText (juce::JSON::toString (juce::var (root)));
}

} // namespace schwan
