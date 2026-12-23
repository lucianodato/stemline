#pragma once

#include "UI/EditorBackend.h"

#include <juce_gui_basics/juce_gui_basics.h>
#include <memory>

namespace stemline
{
struct EditorImpl;

/** The complete Stemline work surface, independent of ARA or a desktop host.
    The plug-in editor and the standalone desktop window both host this view.
*/
class StemlineEditorView final : public juce::Component,
                                 private juce::Timer
{
public:
    explicit StemlineEditorView (EditorBackend& backend);
    ~StemlineEditorView() override;

    void paint (juce::Graphics& g) override;
    void resized() override;

private:
    void timerCallback() override;

    EditorBackend& editorBackend;
    std::unique_ptr<EditorImpl> impl;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemlineEditorView)
};
} // namespace stemline
