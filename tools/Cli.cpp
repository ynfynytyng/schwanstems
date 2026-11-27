// schwanstems-cli: separate a file from the command line, without the plugin.
//
//   schwanstems-cli song.wav out-folder
//   schwanstems-cli song.wav out-folder --model path/to/model.onnx --step 0.75 --coreml
//
// The --stems / --fft / --hop / --chunk switches describe a model other than the built-in one
// (the tests use them with a tiny stand-in network).

#include "../src/engine/StemWorker.h"
#include <iostream>

int main (int argc, char* argv[])
{
    juce::StringArray args (argv + 1, argc - 1);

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

    auto model = schwan::ModelSpec::bsRoformerSw6();
    schwan::Separator::Options options;
    juce::String value, modelPath;

    take ("--model", modelPath);
    if (take ("--stems", value))    model.stems = juce::StringArray::fromTokens (value, ",", "");
    if (take ("--fft", value))      model.fftSize = value.getIntValue();
    if (take ("--hop", value))      model.hop = value.getIntValue();
    if (take ("--chunk", value))    model.chunkSamples = value.getIntValue();
    if (take ("--rate", value))     model.sampleRate = value.getDoubleValue();
    if (take ("--step", value))     options.stepFraction = value.getDoubleValue();
    if (take ("--threads", value))  options.numThreads = value.getIntValue();
    if (flag ("--no-exact-sum"))    options.exactSum = false;
    if (flag ("--coreml"))          options.useCoreML = true;
    if (flag ("--no-arena"))        options.useMemoryArena = false;

    if (args.size() != 2)
    {
        std::cerr << "usage: schwanstems-cli <audio file> <output folder> [--model file.onnx] [--step 0.5]\n"
                     "                       [--coreml] [--threads n] [--no-arena] [--no-exact-sum]\n"
                     "                       [--stems a,b,c --fft n --hop n --chunk n --rate hz]\n";
        return 2;
    }

    const auto cwd = juce::File::getCurrentWorkingDirectory();
    const auto source = cwd.getChildFile (args[0]);
    const auto outDir = cwd.getChildFile (args[1]);
    const auto modelFile = modelPath.isNotEmpty() ? cwd.getChildFile (modelPath) : model.localFile();

    if (! modelFile.existsAsFile())
    {
        std::cerr << "Model not found: " << modelFile.getFullPathName() << "\n"
                  << "Download it from " << model.url << "\n";
        return 1;
    }

    int lastPercent = -1;
    juce::String error, backend;
    const auto start = juce::Time::getMillisecondCounterHiRes();

    const bool ok = schwan::separateFileToFolder (source, outDir, model, modelFile, options,
        [&] (double p, const juce::String& text)
        {
            const int percent = (int) (p * 100.0);
            if (percent != lastPercent)
            {
                lastPercent = percent;
                std::cout << percent << "%  " << text << std::endl;
            }
            return true;
        },
        error, &backend);

    if (! ok)
    {
        std::cerr << "Failed: " << error << "\n";
        return 1;
    }

    const auto seconds = (juce::Time::getMillisecondCounterHiRes() - start) / 1000.0;
    std::cout << "Backend: " << backend << "\n"
              << "Took " << juce::String (seconds, 1) << " s\n"
              << "Stems written to " << outDir.getFullPathName() << "\n";
    return 0;
}
