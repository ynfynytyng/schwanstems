#include "PluginProcessor.h"
#include "PluginEditor.h"

namespace
{
const char* const busNames[SchwanStemsProcessor::maxStems] = { "Vocals", "Drums", "Bass", "Guitar", "Piano", "Other", "Synth", "Orchestral" };

/** Four-point Hermite interpolation between y1 and y2. */
inline float hermite (float y0, float y1, float y2, float y3, float t) noexcept
{
    const float c1 = 0.5f * (y2 - y0);
    const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
    const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
    return ((c3 * t + c2) * t + c1) * t + y1;
}
}

//==============================================================================
juce::AudioProcessor::BusesProperties SchwanStemsProcessor::makeBuses()
{
    auto buses = BusesProperties().withOutput ("Mix", juce::AudioChannelSet::stereo(), true);
    for (auto* name : busNames)
        buses = buses.withOutput (name, juce::AudioChannelSet::stereo(), true);
    return buses;
}

juce::AudioProcessorValueTreeState::ParameterLayout SchwanStemsProcessor::createLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;
    const juce::NormalisableRange<float> gainRange (-60.0f, 12.0f, 0.1f, 2.0f);

    for (int s = 0; s < maxStems; ++s)
    {
        const juce::String label (busNames[s]);
        layout.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { gainId (s), 1 }, label + " Level", gainRange, 0.0f,
                                                                 juce::AudioParameterFloatAttributes().withLabel ("dB")));
        layout.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { muteId (s), 1 }, label + " Mute", false));
        layout.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { soloId (s), 1 }, label + " Solo", false));
    }

    layout.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { "master", 1 }, "Master Level", gainRange, 0.0f,
                                                             juce::AudioParameterFloatAttributes().withLabel ("dB")));
    layout.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "multiOut", 1 }, "Multi-out", false));
    layout.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "followHost", 1 }, "Follow Host", true));
    return layout;
}

SchwanStemsProcessor::SchwanStemsProcessor()
    : juce::AudioProcessor (makeBuses()),
      apvts (*this, nullptr, "SchwanStems", createLayout()),
      model (schwan::ModelSpec::bsRoformerSw6())
{
    for (int s = 0; s < maxStems; ++s)
    {
        gainParams[(size_t) s] = apvts.getRawParameterValue (gainId (s));
        muteParams[(size_t) s] = apvts.getRawParameterValue (muteId (s));
        soloParams[(size_t) s] = apvts.getRawParameterValue (soloId (s));
    }

    masterParam     = apvts.getRawParameterValue ("master");
    multiOutParam   = apvts.getRawParameterValue ("multiOut");
    followHostParam = apvts.getRawParameterValue ("followHost");

    worker.onStatusChanged = [this] { sendChangeMessage(); };

    worker.onStemsReady = [this] (std::shared_ptr<schwan::StemSet> ready)
    {
        {
            const juce::ScopedLock lock (sessionLock);
            stemFolder = ready->directory.getFullPathName();
        }

        {
            const juce::SpinLock::ScopedLockType lock (stemLock);
            stems.swap (ready);
        }

        previewSeek = 0.0;
        sendChangeMessage();
        // `ready` now holds the previous stems and lets go of them here, off the audio thread.
    };

    downloader.onStateChanged = [this]
    {
        if (downloader.getState() == schwan::ModelDownloader::State::done)
        {
            retryPending = true;
            triggerAsyncUpdate();
        }

        sendChangeMessage();
    };
}

SchwanStemsProcessor::~SchwanStemsProcessor()
{
    cancelPendingUpdate();
    downloader.onStateChanged = nullptr;
    downloader.cancel();
    worker.cancel();
}

//==============================================================================
bool SchwanStemsProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    if (! layouts.inputBuses.isEmpty())
        return false;

    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    for (int bus = 1; bus < layouts.outputBuses.size(); ++bus)
    {
        const auto& set = layouts.outputBuses.getReference (bus);
        if (! set.isDisabled() && set != juce::AudioChannelSet::stereo())
            return false;
    }

    return true;
}

void SchwanStemsProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    envelope.assign ((size_t) juce::jmax (64, samplesPerBlock), 0.0f);

    for (int s = 0; s < maxStems; ++s)
    {
        stemGains[(size_t) s].reset (sampleRate, 0.02);
        stemGains[(size_t) s].setCurrentAndTargetValue (juce::Decibels::decibelsToGain (gainParams[(size_t) s]->load(), -59.9f));
    }

    masterGain.reset (sampleRate, 0.02);
    masterGain.setCurrentAndTargetValue (juce::Decibels::decibelsToGain (masterParam->load(), -59.9f));
    playGain.reset (sampleRate, 0.004);
    playGain.setCurrentAndTargetValue (0.0f);
    wasPlaying = false;
}

void SchwanStemsProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    buffer.clear();
    midi.clear();

    const juce::SpinLock::ScopedTryLockType lock (stemLock);
    if (! lock.isLocked() || stems == nullptr || getSampleRate() <= 0.0)
    {
        hostPlaying = false;
        return;
    }

    const auto& set = *stems;
    const int numSamples = buffer.getNumSamples();
    const double ratio = set.sampleRate / getSampleRate();      // stem frames per output sample

    // The plugin's own transport.
    if (const double seek = previewSeek.exchange (-1.0); seek >= 0.0)
        previewFrame = juce::jlimit (0.0, (double) set.numSamples, seek * set.sampleRate);

    bool playing = false;
    double startFrame = nextFrame;

    // The host's transport wins while it is running.
    bool hostIsPlaying = false;
    if (followHostParam->load() > 0.5f)
        if (auto* head = getPlayHead())
            if (const auto position = head->getPosition())
                if (position->getIsPlaying())
                    if (const auto samples = position->getTimeInSamples())
                    {
                        hostIsPlaying = playing = true;
                        startFrame = ((double) *samples - offsetSeconds.load() * getSampleRate()) * ratio;
                        previewFrame = juce::jlimit (0.0, (double) set.numSamples, startFrame);
                    }

    hostPlaying = hostIsPlaying;

    if (! playing && previewPlaying.load())
    {
        if (previewFrame >= (double) set.numSamples)
        {
            previewPlaying = false;
            previewFrame = 0.0;
        }
        else
        {
            playing = true;
            startFrame = previewFrame;
            previewFrame += numSamples * ratio;
        }
    }
    else if (hostIsPlaying)
    {
        previewPlaying = false;
    }

    // Fade in again after a jump (loop, locate) rather than clicking.
    if (playing && wasPlaying && std::abs (startFrame - nextFrame) > 4.0)
        playGain.setCurrentAndTargetValue (0.0f);

    const bool multiOut = multiOutParam->load() > 0.5f;
    const int sliceSize = (int) envelope.size();

    for (int start = 0; start < numSamples; start += sliceSize)
    {
        const int count = juce::jmin (sliceSize, numSamples - start);
        renderSlice (buffer, start, count, set, startFrame + start * ratio, ratio, playing, multiOut);
    }

    // Keep moving while the stop fade plays out; afterwards hold still.
    if (playing || playGain.isSmoothing())
        nextFrame = startFrame + numSamples * ratio;

    wasPlaying = playing;
    playheadSeconds = (playing ? startFrame : previewFrame) / set.sampleRate;
}

void SchwanStemsProcessor::renderSlice (juce::AudioBuffer<float>& buffer, int start, int count, const schwan::StemSet& set,
                                        double startFrame, double ratio, bool playing, bool multiOut)
{
    playGain.setTargetValue (playing ? 1.0f : 0.0f);
    masterGain.setTargetValue (juce::Decibels::decibelsToGain (masterParam->load(), -59.9f));

    bool audible = false;
    for (int n = 0; n < count; ++n)
    {
        envelope[(size_t) n] = playGain.getNextValue() * masterGain.getNextValue();
        audible = audible || envelope[(size_t) n] > 0.0f;
    }

    const int numStems = juce::jmin (maxStems, (int) set.stems.size());

    bool anySolo = false;
    for (int s = 0; s < numStems; ++s)
        anySolo = anySolo || soloParams[(size_t) s]->load() > 0.5f;

    auto mainBus = getBusBuffer (buffer, false, 0);
    const bool integerStep = std::abs (ratio - 1.0) < 1.0e-9;

    for (int s = 0; s < numStems; ++s)
    {
        const bool muted = muteParams[(size_t) s]->load() > 0.5f || (anySolo && soloParams[(size_t) s]->load() < 0.5f);
        auto& gain = stemGains[(size_t) s];
        gain.setTargetValue (muted ? 0.0f : juce::Decibels::decibelsToGain (gainParams[(size_t) s]->load(), -59.9f));

        if (! audible || (! gain.isSmoothing() && gain.getTargetValue() == 0.0f))
        {
            gain.skip (count);
            continue;
        }

        // With Multi-out on, a stem goes to its own bus when the host has that bus switched on.
        auto dest = mainBus;
        if (multiOut && s + 1 < getBusCount (false))
            if (auto* bus = getBus (false, s + 1); bus != nullptr && bus->isEnabled())
                dest = getBusBuffer (buffer, false, s + 1);

        if (dest.getNumChannels() < 2)
        {
            gain.skip (count);
            continue;
        }

        float* left  = dest.getWritePointer (0, start);
        float* right = dest.getWritePointer (1, start);
        const auto& stem = set.stems[(size_t) s];

        for (int n = 0; n < count; ++n)
        {
            const float g = gain.getNextValue() * envelope[(size_t) n];
            const double position = startFrame + n * ratio;

            if (integerStep)
            {
                const auto frame = (juce::int64) std::llround (position);
                left[n]  += g * stem.sample (frame, 0);
                right[n] += g * stem.sample (frame, 1);
            }
            else
            {
                const double whole = std::floor (position);
                const auto frame = (juce::int64) whole;
                const float t = (float) (position - whole);

                left[n]  += g * hermite (stem.sample (frame - 1, 0), stem.sample (frame, 0), stem.sample (frame + 1, 0), stem.sample (frame + 2, 0), t);
                right[n] += g * hermite (stem.sample (frame - 1, 1), stem.sample (frame, 1), stem.sample (frame + 1, 1), stem.sample (frame + 2, 1), t);
            }
        }
    }
}

//==============================================================================
schwan::SeparationSettings SchwanStemsProcessor::currentSettings() const
{
    const juce::ScopedLock lock (sessionLock);
    schwan::SeparationSettings settings;
    settings.stepFraction = quality == 0 ? 0.75 : 0.5;
    settings.compute = compute == 1 ? schwan::Compute::cpu
                     : compute == 2 ? schwan::Compute::coreML
                                    : schwan::Compute::automatic;

    // Auto goes by the speed test (schwanstems-cli --benchmark). Without one it uses the CPU:
    // loading a model into Core ML for the first time can take minutes and cannot be cancelled,
    // which is not something to start inside a DAW unasked.
    settings.measureBackendIfUnknown = false;
    return settings;
}

void SchwanStemsProcessor::loadFile (const juce::File& file)
{
    {
        const juce::ScopedLock lock (sessionLock);
        sourcePath = file.getFullPathName();
        pendingSource = model.isInstalled() ? juce::File() : file;
        notice.clear();
    }

    previewPlaying = false;
    worker.separate (file, schwan::Pipeline::standard (getExtraStems()), currentSettings());
    sendChangeMessage();
}

void SchwanStemsProcessor::cancelWork()
{
    worker.cancel();

    // Cancelled while adding the extra stems? The six stems are finished, so show those.
    const auto sixStems = worker.finishedSixStemFolder();
    if (sixStems != juce::File() && worker.getStatus().state == schwan::StemWorker::State::cancelled)
        worker.loadCached (sixStems);

    sendChangeMessage();
}

juce::String SchwanStemsProcessor::installModelFiles (const juce::StringArray& paths)
{
    juce::StringArray lines;
    for (auto& path : paths)
    {
        juce::String message;
        schwan::installModelFile (juce::File (path), message);
        lines.add (message);
    }

    const auto text = lines.joinIntoString (" ");
    juce::File waiting;
    {
        const juce::ScopedLock lock (sessionLock);
        notice = text;
        if (model.isInstalled())
        {
            waiting = pendingSource;
            pendingSource = juce::File();
        }
    }

    // A song was waiting for the main model: carry on with it.
    if (waiting.existsAsFile() && ! worker.isBusy())
        loadFile (waiting);

    sendChangeMessage();
    return text;
}

juce::String SchwanStemsProcessor::getNotice() const
{
    const juce::ScopedLock lock (sessionLock);
    return notice;
}

int SchwanStemsProcessor::getNumExtraModelsInstalled() const
{
    int count = 0;
    for (auto& extra : schwan::Pipeline::knownExtras())
        count += extra.isInstalled() ? 1 : 0;
    return count;
}

void SchwanStemsProcessor::downloadModel()
{
    if (downloader.getState() != schwan::ModelDownloader::State::downloading)
        downloader.start (model);

    sendChangeMessage();
}

void SchwanStemsProcessor::handleAsyncUpdate()
{
    if (! retryPending.exchange (false))
        return;

    juce::File file;
    {
        const juce::ScopedLock lock (sessionLock);
        file = pendingSource;
        pendingSource = juce::File();
    }

    // The model has just arrived: carry on with the file that was waiting for it.
    if (file.existsAsFile() && ! worker.isBusy())
        loadFile (file);
}

std::shared_ptr<schwan::StemSet> SchwanStemsProcessor::getStems() const
{
    const juce::SpinLock::ScopedLockType lock (stemLock);
    return stems;
}

juce::String SchwanStemsProcessor::getSourceName() const
{
    const juce::ScopedLock lock (sessionLock);
    return sourcePath.isEmpty() ? juce::String() : juce::File (sourcePath).getFileName();
}

int SchwanStemsProcessor::getQuality() const            { const juce::ScopedLock lock (sessionLock); return quality; }
void SchwanStemsProcessor::setQuality (int q)           { const juce::ScopedLock lock (sessionLock); quality = juce::jlimit (0, 1, q); }
int SchwanStemsProcessor::getCompute() const            { const juce::ScopedLock lock (sessionLock); return compute; }
void SchwanStemsProcessor::setCompute (int c)           { const juce::ScopedLock lock (sessionLock); compute = juce::jlimit (0, 2, c); }
bool SchwanStemsProcessor::getExtraStems() const        { const juce::ScopedLock lock (sessionLock); return extraStems; }
void SchwanStemsProcessor::setExtraStems (bool b)       { const juce::ScopedLock lock (sessionLock); extraStems = b; }

//==============================================================================
void SchwanStemsProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();

    {
        const juce::ScopedLock lock (sessionLock);
        state.setProperty ("sourcePath", sourcePath, nullptr);
        state.setProperty ("stemFolder", stemFolder, nullptr);
        state.setProperty ("quality", quality, nullptr);
        state.setProperty ("compute", compute, nullptr);
        state.setProperty ("extraStems", extraStems, nullptr);
    }

    state.setProperty ("offsetSeconds", offsetSeconds.load(), nullptr);

    if (const auto xml = state.createXml())
        copyXmlToBinary (*xml, destData);
}

void SchwanStemsProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    const auto xml = getXmlFromBinary (data, sizeInBytes);
    if (xml == nullptr || ! xml->hasTagName (apvts.state.getType()))
        return;

    const auto state = juce::ValueTree::fromXml (*xml);
    apvts.replaceState (state);

    juce::String folder;
    {
        const juce::ScopedLock lock (sessionLock);
        sourcePath = state.getProperty ("sourcePath").toString();
        stemFolder = state.getProperty ("stemFolder").toString();
        quality    = juce::jlimit (0, 1, (int) state.getProperty ("quality", 1));
        // Sessions saved by v0.1 have a plain "coreML" switch instead of "compute".
        compute    = juce::jlimit (0, 2, (int) state.getProperty ("compute", (bool) state.getProperty ("coreML", false) ? 2 : 0));
        extraStems = (bool) state.getProperty ("extraStems", true);
        folder = stemFolder;
    }

    offsetSeconds = juce::jmax (0.0, (double) state.getProperty ("offsetSeconds", 0.0));

    // Reopen the stems this session was saved with. They live in the cache, so this is quick.
    if (folder.isNotEmpty() && juce::File (folder).getChildFile ("stems.json").existsAsFile())
        worker.loadCached (juce::File (folder));

    sendChangeMessage();
}

juce::AudioProcessorEditor* SchwanStemsProcessor::createEditor()
{
    return new SchwanStemsEditor (*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new SchwanStemsProcessor();
}
