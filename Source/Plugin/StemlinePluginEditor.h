#pragma once

#include "Plugin/StemlineProcessor.h"
#include "UI/StemlineEditor.h"

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_processors_headless/utilities/ARA/juce_AudioProcessor_ARAExtensions.h>

namespace stemline
{
class StemlineAudioProcessorEditor final : public juce::AudioProcessorEditor,
                                           private juce::AudioProcessorEditorARAExtension
{
public:
    explicit StemlineAudioProcessorEditor (StemlineAudioProcessor& processor);
    ~StemlineAudioProcessorEditor() override;

    void resized() override;

    juce::AudioProcessorEditorARAExtension* getARAClientExtensions() override { return this; }

private:
    std::unique_ptr<StemlineEditorView> view;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemlineAudioProcessorEditor)
};
} // namespace stemline
