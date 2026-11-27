#pragma once

#include <juce_audio_utils/juce_audio_utils.h>
#include "engine/StemWorker.h"

/** Plays a separated song back in time with the host, one stereo output per stem.

    Output buses: "Mix" (everything, or nothing when Multi-out is on) followed by eight stem buses. */
class SchwanStemsProcessor final : public juce::AudioProcessor,
                                   public juce::ChangeBroadcaster,
                                   private juce::AsyncUpdater
{
public:
    static constexpr int maxStems = 8;

    SchwanStemsProcessor();
    ~SchwanStemsProcessor() override;

    //==============================================================================
    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout&) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override                         { return true; }

    const juce::String getName() const override             { return "SchwanStems"; }
    bool acceptsMidi() const override                       { return true; }
    bool producesMidi() const override                      { return false; }
    bool isMidiEffect() const override                      { return false; }
    double getTailLengthSeconds() const override            { return 0.0; }

    int getNumPrograms() override                           { return 1; }
    int getCurrentProgram() override                        { return 0; }
    void setCurrentProgram (int) override                   {}
    const juce::String getProgramName (int) override        { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;

    //==============================================================================
    // Everything below is for the editor (message thread).

    /** Separates this file, or reopens its stems if they are already cached. */
    void loadFile (const juce::File&);
    void cancelWork();

    std::shared_ptr<schwan::StemSet> getStems() const;
    schwan::StemWorker::Status getWorkStatus() const        { return worker.getStatus(); }
    bool isWorking() const                                  { return worker.isBusy(); }
    juce::String getSourceName() const;

    const schwan::ModelSpec& getModel() const noexcept      { return model; }
    schwan::ModelDownloader& getDownloader() noexcept       { return downloader; }
    void downloadModel();

    /** 0 = Fast (25% overlap between chunks), 1 = Best (50%). */
    int getQuality() const;
    void setQuality (int);
    /** What runs the models: 0 = Auto (measure once, use Core ML if it is faster), 1 = CPU, 2 = Core ML. */
    int getCompute() const;
    void setCompute (int);

    /** Also separate synth and orchestral (needs their model files; roughly triples the time). */
    bool getExtraStems() const;
    void setExtraStems (bool);
    /** How many of the extra-stem models are installed. */
    int getNumExtraModelsInstalled() const;

    /** Installs model files the user dropped on the plugin. Returns a line to show them. */
    juce::String installModelFiles (const juce::StringArray& paths);
    /** The last message from installModelFiles, shown until the next change of status. */
    juce::String getNotice() const;

    /** Where on the host timeline the song starts, in seconds. */
    double getOffsetSeconds() const noexcept                { return offsetSeconds.load(); }
    void setOffsetSeconds (double seconds)                  { offsetSeconds = juce::jmax (0.0, seconds); }

    /** The plugin's own play button, for auditioning while the host is stopped. */
    void setPreviewPlaying (bool shouldPlay)                { previewPlaying = shouldPlay; }
    bool isPreviewPlaying() const noexcept                  { return previewPlaying.load(); }
    void seekPreview (double seconds)                       { previewSeek = seconds; }

    bool isHostPlaying() const noexcept                     { return hostPlaying.load(); }
    /** Position in the song that is sounding now, in seconds (negative before the song starts). */
    double getPlayheadSeconds() const noexcept              { return playheadSeconds.load(); }

    static juce::String gainId (int stem)                   { return "gain" + juce::String (stem); }
    static juce::String muteId (int stem)                   { return "mute" + juce::String (stem); }
    static juce::String soloId (int stem)                   { return "solo" + juce::String (stem); }

    juce::AudioProcessorValueTreeState apvts;

private:
    static BusesProperties makeBuses();
    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
    void handleAsyncUpdate() override;
    void renderSlice (juce::AudioBuffer<float>&, int start, int count, const schwan::StemSet&,
                      double startFrame, double ratio, bool playing, bool multiOut);
    schwan::SeparationSettings currentSettings() const;

    schwan::ModelSpec model;
    schwan::StemWorker worker;
    schwan::ModelDownloader downloader;

    // The current stems. The audio thread only ever try-locks.
    mutable juce::SpinLock stemLock;
    std::shared_ptr<schwan::StemSet> stems;

    // Session settings that are not automatable parameters.
    mutable juce::CriticalSection sessionLock;
    juce::String sourcePath, stemFolder;
    int quality = 1;
    int compute = 0;
    bool extraStems = true;
    juce::String notice;
    juce::File pendingSource;           // waiting for the model download
    std::atomic<bool> retryPending { false };

    std::atomic<double> offsetSeconds { 0.0 };
    std::atomic<bool> previewPlaying { false };
    std::atomic<double> previewSeek { -1.0 };
    std::atomic<bool> hostPlaying { false };
    std::atomic<double> playheadSeconds { 0.0 };

    // Audio-thread state.
    std::array<std::atomic<float>*, maxStems> gainParams {}, muteParams {}, soloParams {};
    std::atomic<float>* masterParam = nullptr;
    std::atomic<float>* multiOutParam = nullptr;
    std::atomic<float>* followHostParam = nullptr;

    std::array<juce::SmoothedValue<float>, maxStems> stemGains;
    juce::SmoothedValue<float> masterGain, playGain;
    std::vector<float> envelope;
    double previewFrame = 0.0;      // position of the plugin's own transport, in stem frames
    double nextFrame = 0.0;         // where the previous block ended
    bool wasPlaying = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SchwanStemsProcessor)
};
