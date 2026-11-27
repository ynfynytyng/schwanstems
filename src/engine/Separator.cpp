#include "Separator.h"
#include "Stft.h"

#include <onnxruntime_cxx_api.h>
#include <array>
#include <stdexcept>
#include <string>
#include <unordered_map>

#if JUCE_MAC
 #include <sys/sysctl.h>
#endif

namespace schwan
{

struct Separator::Impl
{
    ModelSpec spec;
    Options options;
    juce::String backend;

    Ort::Env env { ORT_LOGGING_LEVEL_WARNING, "schwanstems" };
    std::unique_ptr<Ort::Session> session;
    Ort::RunOptions runOptions;

    static int pickThreadCount (int requested)
    {
        if (requested > 0)
            return requested;

        int cores = juce::SystemStats::getNumPhysicalCpus();

       #if JUCE_MAC
        // On Apple Silicon only the performance cores are worth using: a thread parked on an
        // efficiency core holds everything else up.
        int performanceCores = 0;
        size_t size = sizeof (performanceCores);
        if (sysctlbyname ("hw.perflevel0.physicalcpu", &performanceCores, &size, nullptr, 0) == 0 && performanceCores > 0)
            cores = performanceCores;
       #endif

        // Leave a core for the host's audio thread.
        return juce::jmax (1, cores - 1);
    }

    std::unique_ptr<Ort::Session> createSession (const juce::File& modelFile, bool coreML, int threads)
    {
        Ort::SessionOptions so;
        if (! options.useMemoryArena)
            so.DisableCpuMemArena();

        so.SetIntraOpNumThreads (threads);
        so.SetInterOpNumThreads (1);
        so.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (coreML)
        {
            std::unordered_map<std::string, std::string> providerOptions {
                { "ModelFormat", "MLProgram" },
                { "MLComputeUnits", "ALL" },
                { "ModelCacheDirectory", appDataDirectory().getChildFile ("coreml-cache").getFullPathName().toStdString() }
            };
            appDataDirectory().getChildFile ("coreml-cache").createDirectory();
            so.AppendExecutionProvider ("CoreML", providerOptions);
        }

       #if JUCE_WINDOWS
        return std::make_unique<Ort::Session> (env, modelFile.getFullPathName().toWideCharPointer(), so);
       #else
        return std::make_unique<Ort::Session> (env, modelFile.getFullPathName().toRawUTF8(), so);
       #endif
    }
};

Separator::Separator (const ModelSpec& spec, const juce::File& modelFile, const Options& options)
    : impl (std::make_unique<Impl>())
{
    impl->spec = spec;
    impl->options = options;

    if (! modelFile.existsAsFile())
        throw std::runtime_error (("Model file not found: " + modelFile.getFullPathName()).toStdString());

    const int threads = Impl::pickThreadCount (options.numThreads);

    if (options.useCoreML)
    {
        try
        {
            impl->session = impl->createSession (modelFile, true, threads);
            impl->backend = "Core ML";
        }
        catch (const std::exception& e)
        {
            juce::Logger::writeToLog ("Core ML backend unavailable, using the CPU: " + juce::String (e.what()));
            impl->session.reset();
        }
    }

    if (impl->session == nullptr)
    {
        try
        {
            impl->session = impl->createSession (modelFile, false, threads);
            impl->backend = "CPU (" + juce::String (threads) + (threads == 1 ? " thread)" : " threads)");
        }
        catch (const std::exception& e)
        {
            throw std::runtime_error (std::string ("Could not load the model: ") + e.what());
        }
    }
}

Separator::~Separator() = default;

const ModelSpec& Separator::getSpec() const noexcept        { return impl->spec; }
juce::String Separator::getBackendDescription() const       { return impl->backend; }

bool Separator::process (const juce::AudioBuffer<float>& mix, const Sink& sink, const Progress& progress)
{
    const auto& spec = impl->spec;
    jassert (mix.getNumChannels() == 2);

    const int numStems  = spec.stems.size();
    const int bins      = spec.numBins();
    const int frames    = spec.numFrames();
    const int chunk     = spec.chunkSamples;
    const int valid     = spec.validSamples();
    const auto total    = (juce::int64) mix.getNumSamples();
    const int otherStem = spec.stems.indexOf ("other");

    if (total <= 0 || numStems <= 0)
        return true;

    // Chunk i starts at i * step. Fades cover the region shared with the neighbouring chunk.
    const int step = juce::jlimit (valid / 8, valid - 64, juce::roundToInt ((double) valid * impl->options.stepFraction));
    const int fade = juce::jmin (valid - step, valid / 2);

    juce::int64 numChunks = 1;
    while ((numChunks - 1) * (juce::int64) step + valid < total)
        ++numChunks;

    Stft stft (spec.fftSize, spec.hop, frames);
    jassert (stft.inverseLength() >= valid);

    const size_t planeSize = (size_t) bins * (size_t) frames;
    std::vector<float> inRe (2 * planeSize), inIm (2 * planeSize);
    std::vector<float> chunkIn ((size_t) chunk);
    std::vector<float> chunkOut ((size_t) stft.inverseLength());
    std::vector<float> weight ((size_t) valid), weightSum ((size_t) valid, 0.0f);

    // Running overlap-add, relative to the start of the current chunk.
    std::vector<juce::AudioBuffer<float>> acc ((size_t) numStems);
    std::vector<juce::AudioBuffer<float>> out ((size_t) numStems);
    for (int s = 0; s < numStems; ++s)
    {
        acc[(size_t) s].setSize (2, valid);
        acc[(size_t) s].clear();
        out[(size_t) s].setSize (2, valid);
    }

    const std::array<int64_t, 4> inShape { 1, 2, bins, frames };
    auto memInfo = Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault);

    const std::string inReName  = spec.inputReal.toStdString(),  inImName  = spec.inputImag.toStdString();
    const std::string outReName = spec.outputReal.toStdString(), outImName = spec.outputImag.toStdString();
    const char* inputNames[]  = { inReName.c_str(),  inImName.c_str() };
    const char* outputNames[] = { outReName.c_str(), outImName.c_str() };

    // While this runs, the stop token can abort the network mid-chunk.
    auto* token = impl->options.stopToken;
    impl->runOptions.UnsetTerminate();

    struct InterruptScope
    {
        InterruptScope (StopToken* t, Ort::RunOptions& options) : stopToken (t)
        {
            if (stopToken != nullptr)
            {
                const juce::ScopedLock guard (stopToken->lock);
                stopToken->interrupt = [&options] { options.SetTerminate(); };
            }
        }

        ~InterruptScope()
        {
            if (stopToken != nullptr)
            {
                const juce::ScopedLock guard (stopToken->lock);
                stopToken->interrupt = nullptr;
            }
        }

        StopToken* stopToken;
    } interruptScope (token, impl->runOptions);

    const auto stopped = [token] { return token != nullptr && token->stopRequested(); };

    if (stopped() || (progress && ! progress (0.0)))
        return false;

    for (juce::int64 c = 0; c < numChunks; ++c)
    {
        const juce::int64 offset = c * (juce::int64) step;
        const bool first = (c == 0), last = (c == numChunks - 1);

        // Forward STFT of this chunk (zero-padded past the end of the song).
        for (int ch = 0; ch < 2; ++ch)
        {
            const auto available = (int) juce::jlimit ((juce::int64) 0, (juce::int64) chunk, total - offset);
            std::copy_n (mix.getReadPointer (ch) + offset, available, chunkIn.begin());
            std::fill (chunkIn.begin() + available, chunkIn.end(), 0.0f);

            stft.forward (chunkIn.data(), chunk, inRe.data() + (size_t) ch * planeSize, inIm.data() + (size_t) ch * planeSize);
        }

        // Network.
        std::vector<Ort::Value> outputs;
        try
        {
            std::array<Ort::Value, 2> inputs {
                Ort::Value::CreateTensor<float> (memInfo, inRe.data(), inRe.size(), inShape.data(), inShape.size()),
                Ort::Value::CreateTensor<float> (memInfo, inIm.data(), inIm.size(), inShape.data(), inShape.size())
            };

            outputs = impl->session->Run (impl->runOptions, inputNames, inputs.data(), inputs.size(), outputNames, 2);
        }
        catch (const std::exception& e)
        {
            if (stopped())
                return false;

            throw std::runtime_error (std::string ("The model failed while running: ") + e.what());
        }

        for (auto& value : outputs)
        {
            const auto shape = value.GetTensorTypeAndShapeInfo().GetShape();
            const std::vector<int64_t> expected { 1, numStems, 2, bins, frames };
            if (shape != expected)
                throw std::runtime_error ("The model returned an unexpected output shape. Is this the right model file?");
        }

        const float* outRe = outputs[0].GetTensorData<float>();
        const float* outIm = outputs[1].GetTensorData<float>();

        // Crossfade weights for this chunk.
        for (int n = 0; n < valid; ++n)
        {
            float w = 1.0f;
            if (! first && n < fade)
                w = std::sin (juce::MathConstants<float>::halfPi * ((float) n + 0.5f) / (float) fade);
            if (! last && n >= valid - fade)
                w = std::sin (juce::MathConstants<float>::halfPi * ((float) (valid - n) - 0.5f) / (float) fade);

            weight[(size_t) n] = w * w;
            weightSum[(size_t) n] += w * w;
        }

        // Inverse STFT of every stem into the running overlap-add.
        for (int s = 0; s < numStems; ++s)
        {
            for (int ch = 0; ch < 2; ++ch)
            {
                const size_t plane = ((size_t) s * 2 + (size_t) ch) * planeSize;
                stft.inverse (outRe + plane, outIm + plane, chunkOut.data());

                float* dest = acc[(size_t) s].getWritePointer (ch);
                for (int n = 0; n < valid; ++n)
                    dest[n] += chunkOut[(size_t) n] * weight[(size_t) n];
            }
        }

        // Everything before the next chunk starts is finished.
        const int ready = (int) (last ? juce::jlimit ((juce::int64) 0, (juce::int64) valid, total - offset)
                                      : juce::jmin ((juce::int64) step, total - offset));

        if (ready > 0)
        {
            for (int s = 0; s < numStems; ++s)
                for (int ch = 0; ch < 2; ++ch)
                {
                    const float* src = acc[(size_t) s].getReadPointer (ch);
                    float* dest = out[(size_t) s].getWritePointer (ch);

                    for (int n = 0; n < ready; ++n)
                        dest[n] = weightSum[(size_t) n] > 1.0e-6f ? src[n] / weightSum[(size_t) n] : 0.0f;
                }

            if (impl->options.exactSum && otherStem >= 0)
            {
                for (int ch = 0; ch < 2; ++ch)
                {
                    const float* input = mix.getReadPointer (ch) + offset;
                    float* other = out[(size_t) otherStem].getWritePointer (ch);

                    for (int n = 0; n < ready; ++n)
                    {
                        float sum = 0.0f;
                        for (int s = 0; s < numStems; ++s)
                            sum += out[(size_t) s].getReadPointer (ch)[n];

                        other[n] += input[n] - sum;
                    }
                }
            }

            sink (offset, out, ready);
        }

        // Slide the overlap-add window along by one step.
        if (! last)
        {
            for (int s = 0; s < numStems; ++s)
                for (int ch = 0; ch < 2; ++ch)
                {
                    float* data = acc[(size_t) s].getWritePointer (ch);
                    std::move (data + step, data + valid, data);
                    std::fill (data + (valid - step), data + valid, 0.0f);
                }

            std::move (weightSum.begin() + step, weightSum.end(), weightSum.begin());
            std::fill (weightSum.end() - step, weightSum.end(), 0.0f);
        }

        if (stopped() || (progress && ! progress ((double) (c + 1) / (double) numChunks)))
            return false;
    }

    return true;
}

} // namespace schwan
