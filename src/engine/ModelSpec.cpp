#include "ModelSpec.h"

namespace schwan
{

juce::File appDataDirectory()
{
    auto base = juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory);
   #if JUCE_MAC
    base = base.getChildFile ("Application Support");
   #endif
    return base.getChildFile ("SchwanStems");
}

juce::File modelsDirectory()  { return appDataDirectory().getChildFile ("models"); }
juce::File cacheDirectory()   { return appDataDirectory().getChildFile ("cache"); }

juce::File ModelSpec::localFile() const
{
    return modelsDirectory().getChildFile (fileName);
}

bool ModelSpec::isInstalled() const
{
    const auto file = localFile();
    return file.existsAsFile() && file.getSize() > 1024;
}

ModelSpec ModelSpec::bsRoformerSw6()
{
    ModelSpec m;
    m.id = "bs-roformer-sw-6";
    m.displayName = "BS-RoFormer SW (6 stems)";
    m.fileName = "bs_roformer_sw_6stem_fp16.onnx";
    // Pinned to one revision, and checked against its SHA-256 after downloading.
    m.url = "https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx/resolve/a744f80957374e1735ad70fa122670b7961da8cc/bs_roformer_sw_6stem_fp16.onnx";
    m.sha256 = "d3d2bac77a7023282cb5f35a5807179e34076b60589867b572275f1a8ec36444";
    m.downloadBytes = 353LL * 1000 * 1000;
    m.sampleRate = 44100.0;
    m.fftSize = 2048;
    m.hop = 512;
    m.chunkSamples = 176400;
    m.stems = { "bass", "drums", "other", "vocals", "guitar", "piano" };
    return m;
}

const juce::StringArray& preferredStemOrder()
{
    static const juce::StringArray order { "vocals", "drums", "bass", "guitar", "piano", "keys",
                                           "synth", "strings", "winds", "percussion", "other" };
    return order;
}

juce::Array<int> sortedStemIndices (const juce::StringArray& modelStems)
{
    juce::Array<int> indices;
    for (int i = 0; i < modelStems.size(); ++i)
        indices.add (i);

    const auto rank = [&] (int i)
    {
        const auto r = preferredStemOrder().indexOf (modelStems[i]);
        // "other" always goes last; unknown names sit just before it.
        return r < 0 ? preferredStemOrder().size() - 1 : (modelStems[i] == "other" ? preferredStemOrder().size() : r);
    };

    std::stable_sort (indices.begin(), indices.end(), [&] (int a, int b) { return rank (a) < rank (b); });
    return indices;
}

juce::String prettyStemName (const juce::String& stem)
{
    if (stem.isEmpty())
        return {};
    return stem.substring (0, 1).toUpperCase() + stem.substring (1);
}

} // namespace schwan
