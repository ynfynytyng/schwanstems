// schwanstems-cli: separate a file from the command line, without the plugin.
//
//   schwanstems-cli song.wav out-folder                     six stems, models from the plugin's folder
//   schwanstems-cli song.wav out-folder --extras            also synth and orchestral, if installed
//   schwanstems-cli song.wav out-folder --step 0.75         "Fast" (less overlap between chunks)
//   schwanstems-cli song.wav out-folder --compute coreml    cpu | coreml | auto (the default)
//
//   schwanstems-cli --benchmark                             the speed test: time each installed model on the CPU
//                                                           and on Core ML, and remember which the plugin's
//                                                           "Auto" setting should use. --timeout <seconds>
//                                                           (default 1200) gives up on a Core ML that never finishes.
//
// Model files can be given explicitly with --model, --synth and --orchestral.
// The --stems / --fft / --hop / --chunk / --rate switches describe a base model other than the
// built-in one (the tests use them with a tiny stand-in network).

#include "../src/engine/Separation.h"
#include <cstdlib>
#include <iostream>
#include <thread>

namespace
{
/** One chunk of something music-like for the speed test: notes with harmonics over a noise floor. */
juce::AudioBuffer<float> testSignal (const schwan::ModelSpec& model)
{
    juce::AudioBuffer<float> signal (2, model.validSamples());
    juce::Random random (7);

    for (int n = 0; n < signal.getNumSamples(); ++n)
    {
        const double t = n / model.sampleRate;
        double left = 0.0, right = 0.0;
        int i = 0;

        for (double frequency : { 55.0, 220.0, 329.6, 880.0, 1760.0 })
        {
            const double envelope = 0.5 + 0.5 * std::sin (2.0 * juce::MathConstants<double>::pi * (0.3 + 0.2 * i) * t + i);
            double tone = 0.0;
            for (int h = 1; h <= 5; ++h)
                tone += std::sin (2.0 * juce::MathConstants<double>::pi * frequency * h * t + i * h) / h;

            left += 0.06 * envelope * tone;
            right += 0.06 * (1.0 - 0.1 * i) * envelope * tone;
            ++i;
        }

        signal.setSample (0, n, (float) left + 0.01f * (random.nextFloat() * 2.0f - 1.0f));
        signal.setSample (1, n, (float) right + 0.01f * (random.nextFloat() * 2.0f - 1.0f));
    }

    return signal;
}

int runBenchmark (const schwan::Pipeline& pipeline, schwan::SeparationSettings settings, int timeoutSeconds)
{
    settings.compute = schwan::Compute::automatic;
    settings.retestBackend = true;
    settings.measureBackendIfUnknown = true;

    // Loading a model into Core ML cannot be interrupted from inside, so a watchdog ends the
    // whole program if it takes too long. The CPU result is already on record by then.
    std::thread ([timeoutSeconds]
    {
        std::this_thread::sleep_for (std::chrono::seconds (timeoutSeconds));
        std::cout << "Gave up after " << timeoutSeconds << " seconds: Core ML did not finish. Auto stays on the CPU for that model." << std::endl;
        std::_Exit (4);
    }).detach();

    std::vector<schwan::ModelSpec> models { pipeline.base };
    models.insert (models.end(), pipeline.extras.begin(), pipeline.extras.end());

    std::cout << "Speed test: one chunk on the CPU, then on Core ML, for each model. "
                 "Core ML can take several minutes to load a model the first time." << std::endl;

    for (auto& model : models)
    {
        const auto name = model.displayName.isNotEmpty() ? model.displayName : model.id;

        if (! model.localFile().existsAsFile())
        {
            std::cout << name << ": not installed (" << model.localFile().getFullPathName() << ")" << std::endl;
            continue;
        }

        const auto start = juce::Time::getMillisecondCounterHiRes();
        const auto decision = schwan::chooseBackend (model, testSignal (model), settings,
            [] (const juce::String& text) { std::cout << "  " << text << std::endl; return true; });

        std::cout << name << ": " << (decision.note.isNotEmpty() ? decision.note : juce::String ("no result"))
                  << "  [test took " << juce::roundToInt ((juce::Time::getMillisecondCounterHiRes() - start) / 1000.0) << " s]" << std::endl;
    }

    std::cout << "Results saved in " << schwan::appDataDirectory().getChildFile ("backend.json").getFullPathName() << std::endl;
    return 0;
}
} // namespace

int main (int argc, char* argv[])
{
    juce::StringArray args (argv + 1, argc - 1);
    const auto cwd = juce::File::getCurrentWorkingDirectory();

    const auto take = [&] (const juce::String& name, juce::String& value)
    {
        const int i = args.indexOf (name);
        if (i < 0 || i + 1 >= args.size())
            return false;
        value = args[i + 1];
        args.removeRange (i, 2);
        return true;
    };

    const auto flag = [&] (const juce::String& name)
    {
        const int i = args.indexOf (name);
        if (i < 0)
            return false;
        args.remove (i);
        return true;
    };

    const bool benchmark = flag ("--benchmark");
    const bool wantExtras = flag ("--extras");

    // The speed test covers every model that is installed.
    auto pipeline = schwan::Pipeline::standard (wantExtras || benchmark);
    schwan::SeparationSettings settings;
    juce::String value;
    int timeoutSeconds = 1200;
    if (take ("--timeout", value))  timeoutSeconds = juce::jmax (10, value.getIntValue());

    if (take ("--model", value))    pipeline.base.fileOverride = cwd.getChildFile (value);
    if (take ("--stems", value))    pipeline.base.stems = juce::StringArray::fromTokens (value, ",", "");
    if (take ("--fft", value))      pipeline.base.fftSize = value.getIntValue();
    if (take ("--hop", value))      pipeline.base.hop = value.getIntValue();
    if (take ("--chunk", value))    pipeline.base.chunkSamples = value.getIntValue();
    if (take ("--rate", value))     pipeline.base.sampleRate = value.getDoubleValue();

    // An explicit file for an extra model adds it (or replaces the installed one).
    const auto addExtra = [&] (const char* option, schwan::ModelSpec model)
    {
        if (! take (option, value))
            return;

        model.fileOverride = cwd.getChildFile (value);
        for (auto& existing : pipeline.extras)
            if (existing.id == model.id)
            {
                existing = model;
                return;
            }

        pipeline.extras.push_back (model);
    };

    addExtra ("--synth", schwan::ModelSpec::synth());
    addExtra ("--orchestral", schwan::ModelSpec::orchestral());

    if (take ("--step", value))             settings.stepFraction = value.getDoubleValue();
    if (take ("--threads", value))          settings.numThreads = value.getIntValue();
    if (take ("--coreml-units", value))     settings.coreMLUnits = value;
    if (flag ("--no-exact-sum"))            settings.exactSum = false;
    if (flag ("--no-arena"))                settings.useMemoryArena = false;
    if (flag ("--retest"))                  settings.retestBackend = true;
    if (flag ("--verbose"))                 settings.verbose = true;
    if (flag ("--coreml"))                  settings.compute = schwan::Compute::coreML;

    if (take ("--compute", value))
    {
        if (value == "cpu")             settings.compute = schwan::Compute::cpu;
        else if (value == "coreml")     settings.compute = schwan::Compute::coreML;
        else if (value == "auto")       settings.compute = schwan::Compute::automatic;
        else                            args.add ("?");     // falls through to the usage message
    }

    if (benchmark && args.isEmpty())
        return runBenchmark (pipeline, settings, timeoutSeconds);

    if (args.size() != 2)
    {
        std::cerr << "usage: schwanstems-cli --benchmark [--timeout seconds]\n"
                     "       schwanstems-cli <audio file> <output folder> [--extras] [--step 0.5]\n"
                     "                       [--compute auto|cpu|coreml] [--coreml-units CPUAndGPU|ALL|...] [--retest]\n"
                     "                       [--threads n] [--no-arena] [--no-exact-sum] [--verbose]\n"
                     "                       [--model file.onnx] [--synth file.onnx] [--orchestral file.onnx]\n"
                     "                       [--stems a,b,c --fft n --hop n --chunk n --rate hz]\n";
        return 2;
    }

    const auto source = cwd.getChildFile (args[0]);
    const auto outDir = cwd.getChildFile (args[1]);

    if (! pipeline.base.localFile().existsAsFile())
    {
        std::cerr << "Model not found: " << pipeline.base.localFile().getFullPathName() << "\n";
        if (pipeline.base.url.isNotEmpty())
            std::cerr << "Download it from " << pipeline.base.url << "\n";
        return 1;
    }

    std::cout << "Stems: " << pipeline.stemNames().joinIntoString (", ") << std::endl;

    int lastPercent = -1;
    juce::String lastText, error;
    juce::StringArray summary;
    const auto start = juce::Time::getMillisecondCounterHiRes();

    const bool ok = schwan::separateFileToFolder (source, outDir, pipeline, settings,
        [&] (double p, const juce::String& text)
        {
            const int percent = (int) (p * 100.0);
            if (percent != lastPercent || text.upToFirstOccurrenceOf (" - ", false, false) != lastText)
            {
                lastPercent = percent;
                lastText = text.upToFirstOccurrenceOf (" - ", false, false);
                std::cout << percent << "%  " << text << std::endl;
            }
            return true;
        },
        error, &summary);

    for (auto& line : summary)
        std::cout << line << std::endl;

    if (! ok)
    {
        std::cerr << "Failed: " << error << "\n";
        return 1;
    }

    const auto seconds = (juce::Time::getMillisecondCounterHiRes() - start) / 1000.0;
    std::cout << "Took " << juce::String (seconds, 1) << " s\n"
              << "Stems written to " << outDir.getFullPathName() << "\n";
    return 0;
}
