#include "ModelSpec.h"

namespace schwan
{

juce::File appDataDirectory()
{
    // Tests and scripts can point the whole data folder somewhere else.
    const auto overridden = juce::SystemStats::getEnvironmentVariable ("SCHWANSTEMS_DATA_DIR", {});
    if (overridden.isNotEmpty())
        return juce::File (overridden);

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
    if (fileOverride != juce::File())
        return fileOverride;

    if (preferredFileName.isNotEmpty())
    {
        const auto preferred = modelsDirectory().getChildFile (preferredFileName);
        if (preferred.existsAsFile() && preferred.getSize() > 1024)
            return preferred;
    }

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
    // The same model converted by tools/export_model.py: identical output, but in a form Core ML
    // takes as one piece (it splits the published file into 174).
    m.preferredFileName = "schwanstems_six_stems.onnx";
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

static ModelSpec xlanceExtra (const juce::String& stem)
{
    // Same network as the six-stem model, trained at 48 kHz for one stem. Converted by
    // tools/export_model.py to run on 5 second chunks.
    ModelSpec m;
    m.id = "xlance-" + stem;
    m.displayName = prettyStemName (stem) + " (X-LANCE)";
    m.fileName = "schwanstems_" + stem + ".onnx";
    m.downloadBytes = 212LL * 1000 * 1000;
    m.sampleRate = 48000.0;
    m.fftSize = 2048;
    m.hop = 512;
    m.chunkSamples = 240000;
    m.stems = { stem };
    return m;
}

ModelSpec ModelSpec::synth()        { return xlanceExtra ("synth"); }
ModelSpec ModelSpec::orchestral()   { return xlanceExtra ("orchestral"); }

std::vector<ModelSpec> Pipeline::knownExtras()
{
    return { ModelSpec::synth(), ModelSpec::orchestral() };
}

Pipeline Pipeline::standard (bool wantExtras)
{
    Pipeline p;
    p.base = ModelSpec::bsRoformerSw6();

    if (wantExtras)
        for (auto& extra : knownExtras())
            if (extra.isInstalled())
                p.extras.push_back (extra);

    return p;
}

juce::String Pipeline::id() const
{
    auto text = base.id;
    for (auto& extra : extras)
        text << "+" << extra.id;
    return text;
}

juce::StringArray Pipeline::stemNames() const
{
    auto names = base.stems;
    for (auto& extra : extras)
        names.addArray (extra.stems);
    return names;
}

const juce::StringArray& preferredStemOrder()
{
    // Also the order of the plugin's stem outputs, so "other" stays on output 6 whether or not
    // the extra stems are in use.
    static const juce::StringArray order { "vocals", "drums", "bass", "guitar", "piano", "other", "synth", "orchestral" };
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
        return r < 0 ? preferredStemOrder().size() : r;     // unknown names go last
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
