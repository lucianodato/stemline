#pragma once

#include "Plugin/StemlineProcessor.h"

#include <juce_audio_processors_headless/utilities/ARA/juce_AudioProcessor_ARAExtensions.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <memory>

namespace stemline
{
struct EditorImpl;

class StemlineAudioProcessorEditor final : public juce::AudioProcessorEditor,
                                           private juce::AudioProcessorEditorARAExtension,
                                           private juce::Timer
{
public:
    explicit StemlineAudioProcessorEditor (StemlineAudioProcessor& processor);
    ~StemlineAudioProcessorEditor() override;

    void paint (juce::Graphics& g) override;
    void resized() override;

    juce::AudioProcessorEditorARAExtension* getARAClientExtensions() override { return this; }

private:
    void timerCallback() override;

    StemlineAudioProcessor& stemlineProcessor;
    std::unique_ptr<EditorImpl> impl;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemlineAudioProcessorEditor)
};
} // namespace stemline
