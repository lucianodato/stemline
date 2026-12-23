#include "Plugin/StemlinePluginEditor.h"

namespace stemline
{
StemlineAudioProcessorEditor::StemlineAudioProcessorEditor (StemlineAudioProcessor& p)
    : juce::AudioProcessorEditor (&p),
      juce::AudioProcessorEditorARAExtension (&p)
{
    setOpaque (true);
    setResizable (true, true);
    setResizeLimits (900, 680, 1800, 1200);
    setSize (1080, 760);
    view = std::make_unique<StemlineEditorView> (p);
    addAndMakeVisible (*view);
}

StemlineAudioProcessorEditor::~StemlineAudioProcessorEditor() = default;

void StemlineAudioProcessorEditor::resized()
{
    if (view != nullptr)
        view->setBounds (getLocalBounds());
}
} // namespace stemline
