#include "PluginEditor.h"

namespace
{
namespace colours
{
    const juce::Colour background { 0xff14161b };
    const juce::Colour panel      { 0xff1d2027 };
    const juce::Colour panelLight { 0xff272b34 };
    const juce::Colour text       { 0xffe9eaee };
    const juce::Colour dim        { 0xff8b909c };
    const juce::Colour accent     { 0xff4fd1c5 };
    const juce::Colour error      { 0xffff7a7a };

    const juce::Colour stems[SchwanStemsProcessor::maxStems] = {
        juce::Colour (0xffff6b8a), juce::Colour (0xffffb347), juce::Colour (0xff8f7dff), juce::Colour (0xff4fd1a5),
        juce::Colour (0xff4fb3ff), juce::Colour (0xffb8bcc6), juce::Colour (0xffe080ff), juce::Colour (0xffffe066)
    };
}

constexpr int editorWidth = 860;
constexpr int headerHeight = 58;
constexpr int statusHeight = 34;
constexpr int rowHeight = 50;
constexpr int footerHeight = 54;
constexpr int margin = 12;

juce::Font font (float size, bool bold = false)
{
    return juce::Font (juce::FontOptions (size, bold ? juce::Font::bold : juce::Font::plain));
}

juce::String formatTime (double seconds)
{
    const int total = juce::jmax (0, juce::roundToInt (seconds));
    return juce::String (total / 60) + ":" + juce::String (total % 60).paddedLeft ('0', 2);
}

void styleButton (juce::Button& button)
{
    button.setColour (juce::TextButton::buttonColourId, colours::panelLight);
    button.setColour (juce::TextButton::buttonOnColourId, colours::accent);
    button.setColour (juce::TextButton::textColourOffId, colours::text);
    button.setColour (juce::TextButton::textColourOnId, colours::background);
    button.setColour (juce::ToggleButton::textColourId, colours::text);
    button.setColour (juce::ToggleButton::tickColourId, colours::accent);
    button.setColour (juce::ToggleButton::tickDisabledColourId, colours::dim);
}

void styleSlider (juce::Slider& slider, juce::Colour colour)
{
    slider.setSliderStyle (juce::Slider::LinearHorizontal);
    slider.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
    slider.setColour (juce::Slider::trackColourId, colour.withAlpha (0.8f));
    slider.setColour (juce::Slider::backgroundColourId, colours::panelLight);
    slider.setColour (juce::Slider::thumbColourId, colours::text);
    slider.setDoubleClickReturnValue (true, 0.0);
    slider.setPopupDisplayEnabled (true, true, nullptr);
    slider.setTextValueSuffix (" dB");
}
} // namespace

//==============================================================================
/** A grip that starts a drag of one or more files out of the plugin and into the host. */
class SchwanStemsEditor::DragHandle final : public juce::Component,
                                            public juce::SettableTooltipClient
{
public:
    DragHandle (juce::String labelText, juce::Colour c) : label (std::move (labelText)), colour (c)
    {
        setMouseCursor (juce::MouseCursor::DraggingHandCursor);
    }

    std::function<juce::StringArray()> getFiles;

    void paint (juce::Graphics& g) override
    {
        const auto area = getLocalBounds().toFloat().reduced (1.0f);
        const bool active = isEnabled();

        g.setColour (colours::panelLight.withAlpha (active ? 1.0f : 0.5f));
        g.fillRoundedRectangle (area, 5.0f);
        g.setColour (colour.withAlpha (active ? (isMouseOver() ? 1.0f : 0.7f) : 0.25f));
        g.drawRoundedRectangle (area, 5.0f, 1.0f);

        // Grip dots, then the label if there is room.
        auto dots = getLocalBounds().removeFromLeft (label.isEmpty() ? getWidth() : 22).toFloat();
        for (int column = 0; column < 2; ++column)
            for (int row = 0; row < 3; ++row)
                g.fillEllipse (dots.getCentreX() - 4.5f + (float) column * 6.0f, dots.getCentreY() - 7.5f + (float) row * 6.0f, 3.0f, 3.0f);

        if (label.isNotEmpty())
        {
            g.setColour (colours::text.withAlpha (active ? 1.0f : 0.4f));
            g.setFont (font (13.0f));
            g.drawText (label, getLocalBounds().withTrimmedLeft (22).withTrimmedRight (6), juce::Justification::centredLeft);
        }
    }

    void mouseEnter (const juce::MouseEvent&) override  { repaint(); }
    void mouseExit (const juce::MouseEvent&) override   { repaint(); }
    void mouseDown (const juce::MouseEvent&) override   { dragging = false; }

    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (dragging || ! isEnabled() || e.getDistanceFromDragStart() < 5 || getFiles == nullptr)
            return;

        const auto files = getFiles();
        if (files.isEmpty())
            return;

        dragging = true;
        juce::DragAndDropContainer::performExternalDragDropOfFiles (files, false, this);
    }

private:
    juce::String label;
    juce::Colour colour;
    bool dragging = false;
};

//==============================================================================
class SchwanStemsEditor::StemRow final : public juce::Component
{
public:
    StemRow (SchwanStemsProcessor& p, int stemIndex)
        : processor (p), index (stemIndex), colour (colours::stems[stemIndex]), handle ({}, colours::stems[stemIndex])
    {
        for (auto* b : { &muteButton, &soloButton })
        {
            styleButton (*b);
            b->setClickingTogglesState (true);
            addAndMakeVisible (*b);
        }

        muteButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xffff8a5c));
        soloButton.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xffffe066));
        muteButton.setTooltip ("Mute");
        soloButton.setTooltip ("Solo");

        styleSlider (gainSlider, colour);
        addAndMakeVisible (gainSlider);
        addAndMakeVisible (handle);
        handle.setTooltip ("Drag this stem into a track in your DAW");

        handle.getFiles = [this]
        {
            juce::StringArray files;
            if (stems != nullptr && index < (int) stems->stems.size())
                files.add (stems->stems[(size_t) index].file.getFullPathName());
            return files;
        };

        muteAttachment = std::make_unique<ButtonAttachment> (processor.apvts, SchwanStemsProcessor::muteId (index), muteButton);
        soloAttachment = std::make_unique<ButtonAttachment> (processor.apvts, SchwanStemsProcessor::soloId (index), soloButton);
        gainAttachment = std::make_unique<SliderAttachment> (processor.apvts, SchwanStemsProcessor::gainId (index), gainSlider);
    }

    void setStems (std::shared_ptr<schwan::StemSet> newStems)
    {
        stems = std::move (newStems);
        const bool present = stem() != nullptr;

        for (auto* c : std::initializer_list<juce::Component*> { &muteButton, &soloButton, &gainSlider, &handle })
        {
            c->setEnabled (present);
            c->setAlpha (present ? 1.0f : 0.35f);
        }

        repaint();
    }

    void setPlayhead (double seconds)
    {
        if (stems == nullptr)
            return;

        const auto area = waveArea();
        const int x = area.getX() + juce::roundToInt (area.getWidth() * seconds / juce::jmax (0.001, stems->lengthInSeconds()));

        if (x != playheadX)
        {
            repaint (juce::jmin (x, playheadX) - 2, 0, std::abs (x - playheadX) + 4, getHeight());
            playheadX = x;
        }
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced (0, 3);
        area.removeFromLeft (112);
        handle.setBounds (area.removeFromRight (30).reduced (2, 6));
        area.removeFromRight (6);
        gainSlider.setBounds (area.removeFromRight (130).reduced (0, 8));
        area.removeFromRight (6);
        soloButton.setBounds (area.removeFromRight (30).reduced (2, 9));
        muteButton.setBounds (area.removeFromRight (30).reduced (2, 9));
    }

    void paint (juce::Graphics& g) override
    {
        const auto* s = stem();
        const auto bounds = getLocalBounds().reduced (0, 3).toFloat();

        g.setColour (colours::panel);
        g.fillRoundedRectangle (bounds, 6.0f);
        g.setColour (colour.withAlpha (s != nullptr ? 1.0f : 0.2f));
        g.fillRoundedRectangle (bounds.withWidth (4.0f), 2.0f);

        g.setFont (font (15.0f, true));
        g.setColour (s != nullptr ? colours::text : colours::dim.withAlpha (0.5f));
        const auto nameArea = getLocalBounds().withWidth (112).withTrimmedLeft (14);

        if (s == nullptr)
        {
            g.drawText ("Output " + juce::String (index + 1), nameArea, juce::Justification::centredLeft);
            return;
        }

        g.drawText (schwan::prettyStemName (s->name), nameArea.withTrimmedBottom (s->silent ? 14 : 0), juce::Justification::centredLeft);

        if (s->silent)
        {
            g.setFont (font (11.0f));
            g.setColour (colours::dim);
            g.drawText ("nothing found", nameArea.withTrimmedTop (22), juce::Justification::centredLeft);
        }

        // Waveform.
        const auto wave = waveArea();
        const float mid = (float) wave.getCentreY();
        const float half = (float) wave.getHeight() * 0.5f;
        const int points = (int) s->overview.size();

        g.setColour (colour.withAlpha (s->silent ? 0.25f : 0.85f));
        for (int x = 0; x < wave.getWidth(); ++x)
        {
            const int from = x * points / wave.getWidth();
            const int to = juce::jmax (from + 1, (x + 1) * points / wave.getWidth());
            float peak = 0.0f;
            for (int i = from; i < to && i < points; ++i)
                peak = juce::jmax (peak, s->overview[(size_t) i]);

            const float h = juce::jmax (0.5f, juce::jmin (1.0f, std::sqrt (peak)) * half);
            g.fillRect ((float) (wave.getX() + x), mid - h, 1.0f, h * 2.0f);
        }

        if (playheadX >= wave.getX() && playheadX <= wave.getRight())
        {
            g.setColour (colours::text);
            g.fillRect (playheadX, wave.getY() - 2, 1, wave.getHeight() + 4);
        }
    }

    void mouseDown (const juce::MouseEvent& e) override     { seek (e); }
    void mouseDrag (const juce::MouseEvent& e) override     { seek (e); }

private:
    const schwan::StemSet::Stem* stem() const
    {
        return stems != nullptr && index < (int) stems->stems.size() ? &stems->stems[(size_t) index] : nullptr;
    }

    juce::Rectangle<int> waveArea() const
    {
        return getLocalBounds().reduced (0, 9).withTrimmedLeft (112).withTrimmedRight (30 + 6 + 130 + 6 + 60 + 10);
    }

    void seek (const juce::MouseEvent& e)
    {
        const auto wave = waveArea();
        if (stems == nullptr || ! wave.expanded (0, 9).contains (e.getMouseDownPosition()))
            return;

        const double fraction = juce::jlimit (0.0, 1.0, (double) (e.x - wave.getX()) / (double) wave.getWidth());
        processor.seekPreview (fraction * stems->lengthInSeconds());
    }

    SchwanStemsProcessor& processor;
    const int index;
    const juce::Colour colour;
    std::shared_ptr<schwan::StemSet> stems;

    juce::TextButton muteButton { "M" }, soloButton { "S" };
    juce::Slider gainSlider;
    DragHandle handle;
    std::unique_ptr<ButtonAttachment> muteAttachment, soloAttachment;
    std::unique_ptr<SliderAttachment> gainAttachment;
    int playheadX = -100;
};

//==============================================================================
SchwanStemsEditor::SchwanStemsEditor (SchwanStemsProcessor& p)
    : juce::AudioProcessorEditor (&p), processor (p)
{
    for (auto* b : std::initializer_list<juce::Button*> { &openButton, &actionButton, &playButton, &showFilesButton,
                                                          &extraStemsButton, &followHostButton, &multiOutButton })
    {
        styleButton (*b);
        addAndMakeVisible (*b);
    }

    openButton.onClick = [this] { openFile(); };

    actionButton.onClick = [this]
    {
        switch (action)
        {
            case Action::download:        processor.downloadModel(); break;
            case Action::cancelDownload:  processor.getDownloader().cancel(); break;
            case Action::cancelWork:      processor.cancelWork(); break;
            case Action::none:            break;
        }

        refresh();
    };

    playButton.onClick = [this]
    {
        processor.setPreviewPlaying (! processor.isPreviewPlaying());
        refresh();
    };

    showFilesButton.setTooltip ("Show the stem files in Finder");
    showFilesButton.onClick = [this]
    {
        if (stems != nullptr)
            stems->directory.getChildFile ("stems.json").revealToUser();
    };

    qualityBox.addItem ("Best (slower)", 2);
    qualityBox.addItem ("Fast", 1);
    qualityBox.setSelectedId (processor.getQuality() + 1, juce::dontSendNotification);
    qualityBox.setTooltip ("How much neighbouring chunks overlap. Applies to the next file you separate.");
    qualityBox.setColour (juce::ComboBox::backgroundColourId, colours::panelLight);
    qualityBox.setColour (juce::ComboBox::textColourId, colours::text);
    qualityBox.setColour (juce::ComboBox::outlineColourId, juce::Colours::transparentBlack);
    qualityBox.onChange = [this] { processor.setQuality (qualityBox.getSelectedId() - 1); };
    addAndMakeVisible (qualityBox);

    computeBox.addItem ("Auto", 1);
    computeBox.addItem ("CPU", 2);
    computeBox.addItem ("Core ML", 3);
    computeBox.setSelectedId (processor.getCompute() + 1, juce::dontSendNotification);
    computeBox.setTooltip ("What runs the models. Auto uses Core ML (the GPU) for the models where the speed test found it faster "
                           "and just as accurate, and the CPU otherwise; see the README for how to run the speed test. "
                           "Core ML forces it: the first use of each model can take several minutes to load and cannot be cancelled.");
    computeBox.setColour (juce::ComboBox::backgroundColourId, colours::panelLight);
    computeBox.setColour (juce::ComboBox::textColourId, colours::text);
    computeBox.setColour (juce::ComboBox::outlineColourId, juce::Colours::transparentBlack);
    computeBox.onChange = [this] { processor.setCompute (computeBox.getSelectedId() - 1); };
    addAndMakeVisible (computeBox);
   #if ! JUCE_MAC
    computeBox.setVisible (false);
   #endif

    extraStemsButton.setToggleState (processor.getExtraStems(), juce::dontSendNotification);
    extraStemsButton.onClick = [this] { processor.setExtraStems (extraStemsButton.getToggleState()); };

    followHostButton.setTooltip ("Play in time with the host's transport");
    multiOutButton.setTooltip ("Send each stem to its own output instead of the main mix");
    followHostAttachment = std::make_unique<ButtonAttachment> (processor.apvts, "followHost", followHostButton);
    multiOutAttachment   = std::make_unique<ButtonAttachment> (processor.apvts, "multiOut", multiOutButton);

    for (auto* l : { &offsetCaption, &masterCaption })
    {
        l->setFont (font (13.0f));
        l->setColour (juce::Label::textColourId, colours::dim);
        l->setJustificationType (juce::Justification::centredRight);
        addAndMakeVisible (*l);
    }

    offsetCaption.setText ("Starts at", juce::dontSendNotification);
    masterCaption.setText ("Master", juce::dontSendNotification);

    offsetLabel.setEditable (true);
    offsetLabel.setFont (font (13.0f));
    offsetLabel.setColour (juce::Label::textColourId, colours::text);
    offsetLabel.setColour (juce::Label::backgroundColourId, colours::panelLight);
    offsetLabel.setJustificationType (juce::Justification::centred);
    offsetLabel.setTooltip ("Where on the host timeline the song begins, in seconds");
    offsetLabel.onTextChange = [this]
    {
        processor.setOffsetSeconds (offsetLabel.getText().retainCharacters ("0123456789.").getDoubleValue());
        refresh();
    };
    addAndMakeVisible (offsetLabel);

    styleSlider (masterSlider, colours::accent);
    addAndMakeVisible (masterSlider);
    masterAttachment = std::make_unique<SliderAttachment> (processor.apvts, "master", masterSlider);

    dragAllHandle = std::make_unique<DragHandle> ("Drag all stems", colours::accent);
    dragAllHandle->setTooltip ("Drag every stem that has something in it into your DAW at once");
    dragAllHandle->getFiles = [this]
    {
        juce::StringArray files;
        if (stems != nullptr)
            for (auto& s : stems->stems)
                if (! s.silent)
                    files.add (s.file.getFullPathName());
        return files;
    };
    addAndMakeVisible (*dragAllHandle);

    for (int s = 0; s < SchwanStemsProcessor::maxStems; ++s)
        addAndMakeVisible (rows.add (new StemRow (processor, s)));

    setSize (editorWidth, headerHeight + statusHeight + rowHeight * SchwanStemsProcessor::maxStems + footerHeight + margin);

    processor.addChangeListener (this);
    refresh();
    startTimerHz (30);
}

SchwanStemsEditor::~SchwanStemsEditor()
{
    processor.removeChangeListener (this);
}

//==============================================================================
juce::Rectangle<int> SchwanStemsEditor::statusArea() const
{
    return { margin, headerHeight, getWidth() - 2 * margin, statusHeight - 6 };
}

void SchwanStemsEditor::paint (juce::Graphics& g)
{
    g.fillAll (colours::background);

    // Title and file name.
    g.setColour (colours::text);
    g.setFont (font (21.0f, true));
    g.drawText ("SchwanStems", margin, 0, 150, headerHeight, juce::Justification::centredLeft);

    auto nameArea = juce::Rectangle<int> (margin + 150, 0, extraStemsButton.getX() - margin - 160, headerHeight);
    const auto sourceName = processor.getSourceName();
    g.setFont (font (14.0f));
    g.setColour (sourceName.isEmpty() ? colours::dim : colours::text);
    g.drawText (sourceName.isEmpty() ? "Drop a song anywhere on this window" : sourceName, nameArea, juce::Justification::centredLeft);

    // Status strip.
    auto status = statusArea();
    if (actionButton.isVisible())
        status.setRight (actionButton.getX() - 8);

    g.setColour (colours::panel);
    g.fillRoundedRectangle (status.toFloat(), 5.0f);

    if (statusProgress >= 0.0)
    {
        g.setColour (colours::accent.withAlpha (0.35f));
        g.fillRoundedRectangle (status.toFloat().withWidth ((float) status.getWidth() * (float) juce::jlimit (0.0, 1.0, statusProgress)), 5.0f);
    }

    g.setColour (statusIsError ? colours::error : colours::text);
    g.setFont (font (13.0f));
    g.drawText (statusText, status.reduced (10, 0), juce::Justification::centredLeft);

    if (statusProgress >= 0.0)
        g.drawText (juce::String (juce::roundToInt (statusProgress * 100.0)) + "%", status.reduced (10, 0), juce::Justification::centredRight);

    if (dragHover)
    {
        g.setColour (colours::accent.withAlpha (0.12f));
        g.fillAll();
        g.setColour (colours::accent);
        g.drawRect (getLocalBounds(), 2);
    }
}

void SchwanStemsEditor::resized()
{
    auto header = getLocalBounds().removeFromTop (headerHeight).reduced (margin, 14);
    openButton.setBounds (header.removeFromRight (84));
    header.removeFromRight (8);
    qualityBox.setBounds (header.removeFromRight (128));
    header.removeFromRight (8);
    if (computeBox.isVisible())
    {
        computeBox.setBounds (header.removeFromRight (96));
        header.removeFromRight (8);
    }
    extraStemsButton.setBounds (header.removeFromRight (112));

    actionButton.setBounds (statusArea().removeFromRight (150));

    auto rowsArea = getLocalBounds().withTrimmedTop (headerHeight + statusHeight).reduced (margin, 0);
    for (auto* row : rows)
        row->setBounds (rowsArea.removeFromTop (rowHeight));

    auto footer = getLocalBounds().removeFromBottom (footerHeight + margin).reduced (margin, 0).withTrimmedTop (8).withTrimmedBottom (margin + 6);
    playButton.setBounds (footer.removeFromLeft (70));
    footer.removeFromLeft (12);
    followHostButton.setBounds (footer.removeFromLeft (108));
    multiOutButton.setBounds (footer.removeFromLeft (98));
    offsetCaption.setBounds (footer.removeFromLeft (62));
    footer.removeFromLeft (4);
    offsetLabel.setBounds (footer.removeFromLeft (70).reduced (0, 3));

    showFilesButton.setBounds (footer.removeFromRight (88));
    footer.removeFromRight (8);
    dragAllHandle->setBounds (footer.removeFromRight (128));
    footer.removeFromRight (12);
    masterSlider.setBounds (footer.removeFromRight (120));
    masterCaption.setBounds (footer.removeFromRight (54));
}

//==============================================================================
static bool allModelFiles (const juce::StringArray& files)
{
    for (auto& path : files)
        if (! juce::File (path).hasFileExtension ("onnx"))
            return false;

    return ! files.isEmpty();
}

bool SchwanStemsEditor::isInterestedInFileDrag (const juce::StringArray& files)
{
    // One song to separate, or model files to install.
    if (allModelFiles (files))
        return true;

    return files.size() == 1 && juce::File (files[0]).hasFileExtension ("wav;aif;aiff;flac;mp3;m4a;aac;ogg;caf;alac");
}

void SchwanStemsEditor::filesDropped (const juce::StringArray& files, int, int)
{
    dragHover = false;

    if (allModelFiles (files))
        processor.installModelFiles (files);
    else if (files.size() == 1)
        processor.loadFile (juce::File (files[0]));

    refresh();
}

void SchwanStemsEditor::openFile()
{
    chooser = std::make_unique<juce::FileChooser> ("Choose a song to separate", juce::File(),
                                                   "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.m4a;*.aac;*.ogg;*.caf");

    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                          [safe = juce::Component::SafePointer<SchwanStemsEditor> (this)] (const juce::FileChooser& fc)
                          {
                              const auto file = fc.getResult();
                              if (safe != nullptr && file.existsAsFile())
                              {
                                  safe->processor.loadFile (file);
                                  safe->refresh();
                              }
                          });
}

void SchwanStemsEditor::updateStatus()
{
    using WorkState = schwan::StemWorker::State;
    using DownloadState = schwan::ModelDownloader::State;

    const auto work = processor.getWorkStatus();
    const auto& model = processor.getModel();
    auto& downloader = processor.getDownloader();
    const auto megabytes = juce::String (juce::roundToInt ((double) model.downloadBytes / 1.0e6)) + " MB";

    auto newAction = Action::none;
    juce::String text;
    double progress = -1.0;
    bool isError = false;

    if (downloader.getState() == DownloadState::downloading)
    {
        text = "Downloading the separation model (" + megabytes + ")";
        progress = downloader.getProgress();
        newAction = Action::cancelDownload;
    }
    else if (processor.isWorking() && work.state == WorkState::working)
    {
        text = work.message;
        progress = work.progress;
        newAction = Action::cancelWork;
    }
    else if (! model.isInstalled())
    {
        if (downloader.getState() == DownloadState::failed)
        {
            text = downloader.getError();
            isError = true;
        }
        else
        {
            text = "The separation model is not installed yet. It is a one-time " + megabytes + " download from Hugging Face.";
        }

        newAction = Action::download;
    }
    else if (work.state == WorkState::failed)
    {
        text = work.message;
        isError = true;
    }
    else if (const auto notice = processor.getNotice(); notice.isNotEmpty())
    {
        text = notice;      // what happened to the model files that were just dropped here
    }
    else if (stems != nullptr)
    {
        int found = 0;
        for (auto& s : stems->stems)
            found += s.silent ? 0 : 1;

        text = juce::String (found) + " stems  -  " + formatTime (stems->lengthInSeconds())
             + "  -  drag a row's grip into a track, or switch on Multi-out and pick the outputs in your DAW";
    }
    else
    {
        text = "Ready. Drop a song on this window or click Open.";
    }

    const bool changed = text != statusText || std::abs (progress - statusProgress) > 0.001 || isError != statusIsError || newAction != action;
    statusText = text;
    statusProgress = progress;
    statusIsError = isError;

    if (newAction != action || actionButton.isVisible() != (newAction != Action::none))
    {
        action = newAction;
        actionButton.setVisible (action != Action::none);
        actionButton.setButtonText (action == Action::download ? "Download model" : "Cancel");
    }

    if (changed)
        repaint (0, 0, getWidth(), headerHeight + statusHeight);
}

void SchwanStemsEditor::refresh()
{
    auto current = processor.getStems();

    if (current != stems)
    {
        stems = std::move (current);
        for (auto* row : rows)
            row->setStems (stems);
        lastPlayhead = -1.0;
    }

    const bool haveStems = stems != nullptr;
    playButton.setEnabled (haveStems);
    showFilesButton.setEnabled (haveStems);
    dragAllHandle->setEnabled (haveStems);
    dragAllHandle->repaint();
    playButton.setButtonText (processor.isPreviewPlaying() ? "Stop" : "Play");

    if (! offsetLabel.isBeingEdited())
        offsetLabel.setText (juce::String (processor.getOffsetSeconds(), 2) + " s", juce::dontSendNotification);

    // The extra stems need their own model files.
    const int extrasInstalled = processor.getNumExtraModelsInstalled();
    extraStemsButton.setEnabled (extrasInstalled > 0);
    extraStemsButton.setTooltip (extrasInstalled > 0
        ? "Also separate synth and orchestral, taken out of what would otherwise be in Other. "
          "Takes about three times as long. Applies to the next song you separate."
        : "Adds synth and orchestral stems. They need two more model files: download schwanstems_synth.onnx and "
          "schwanstems_orchestral.onnx from this project's \"models\" release on GitHub and drop them on this window.");

    updateStatus();
    repaint();
}

void SchwanStemsEditor::timerCallback()
{
    updateStatus();

    const bool previewing = processor.isPreviewPlaying();
    if (playButton.getButtonText() != (previewing ? "Stop" : "Play"))
        playButton.setButtonText (previewing ? "Stop" : "Play");

    const double playhead = processor.getPlayheadSeconds();
    if (std::abs (playhead - lastPlayhead) > 1.0e-4)
    {
        lastPlayhead = playhead;
        for (auto* row : rows)
            row->setPlayhead (playhead);
    }
}
