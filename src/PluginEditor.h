#pragma once

#include "PluginProcessor.h"

class SchwanStemsEditor final : public juce::AudioProcessorEditor,
                                public juce::FileDragAndDropTarget,
                                private juce::ChangeListener,
                                private juce::Timer
{
public:
    explicit SchwanStemsEditor (SchwanStemsProcessor&);
    ~SchwanStemsEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;

    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void fileDragEnter (const juce::StringArray&, int, int) override    { dragHover = true;  repaint(); }
    void fileDragExit (const juce::StringArray&) override               { dragHover = false; repaint(); }
    void filesDropped (const juce::StringArray& files, int, int) override;

private:
    class StemRow;
    class DragHandle;

    void changeListenerCallback (juce::ChangeBroadcaster*) override     { refresh(); }
    void timerCallback() override;
    void refresh();
    void updateStatus();
    void openFile();
    juce::Rectangle<int> statusArea() const;

    SchwanStemsProcessor& processor;
    std::shared_ptr<schwan::StemSet> stems;

    juce::TextButton openButton { "Open..." }, actionButton, playButton { "Play" }, showFilesButton { "Show files" };
    juce::ComboBox qualityBox, computeBox;
    juce::ToggleButton extraStemsButton { "Extra stems" }, followHostButton { "Follow host" }, multiOutButton { "Multi-out" };
    juce::Label offsetCaption, offsetLabel, masterCaption;
    juce::Slider masterSlider;
    std::unique_ptr<DragHandle> dragAllHandle;
    juce::OwnedArray<StemRow> rows;

    using SliderAttachment = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ButtonAttachment = juce::AudioProcessorValueTreeState::ButtonAttachment;
    std::unique_ptr<SliderAttachment> masterAttachment;
    std::unique_ptr<ButtonAttachment> followHostAttachment, multiOutAttachment;

    std::unique_ptr<juce::FileChooser> chooser;
    juce::TooltipWindow tooltips { this, 700 };

    enum class Action { none, download, cancelDownload, cancelWork };
    Action action = Action::none;
    juce::String statusText;
    double statusProgress = -1.0;       // negative: no bar
    bool statusIsError = false;
    bool dragHover = false;
    double lastPlayhead = -1.0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SchwanStemsEditor)
};
