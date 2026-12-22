#pragma once

#include "ARA/StemlinePlaybackRenderer.h"

#include <juce_audio_processors_headless/utilities/ARA/juce_ARADocumentController.h>

namespace stemline
{
class StemlineDocumentController;

/** Editor renderer role with a destruction hook. REAPER creates the editor
    and playback roles of each Stemline insert as separate VST3 instances, in
    matching order. Tracking live editor renderers lets us pair them reliably.
*/
class StemlineEditorRenderer final : public juce::ARAEditorRenderer
{
public:
    StemlineEditorRenderer (ARA::PlugIn::DocumentController* documentController,
                            StemlineDocumentController& controller);
    ~StemlineEditorRenderer() override;

private:
    StemlineDocumentController& ownerController;
};

/** Per-modification plug-in state persisted in the ARA archive. */
class StemlineAudioModification final : public juce::ARAAudioModification
{
public:
    StemlineAudioModification (juce::ARAAudioSource* audioSource,
                               ARA::ARAAudioModificationHostRef hostRef,
                               const juce::ARAAudioModification* optionalModificationToClone);

    juce::String savedState;
    bool hasAppliedArchiveState = false;
};

class StemlineDocumentController final : public juce::ARADocumentControllerSpecialisation
{
public:
    StemlineDocumentController (const ARA::PlugIn::PlugInEntry* entry,
                                const ARA::ARADocumentControllerHostInstance* instance);

    /** Maps the editor-role instance to the PlaybackRenderer for the same
        inserted Stemline instance so the UI and audio processing share one
        Session. Returns nullptr if no pairing is available yet.
    */
    StemlinePlaybackRenderer* findPlaybackRendererForEditor (juce::ARAEditorRenderer* editor) noexcept;

    void editorRendererDestroyed (juce::ARAEditorRenderer* editor) noexcept;
    void playbackRendererDestroyed (StemlinePlaybackRenderer* renderer) noexcept;

    /** Called from the renderer's message-thread timer once it knows which
        modification is active. Applies restored archive state at most once per
        restored modification to that renderer's own Session.
    */
    void applySavedStateIfPresent (juce::ARAAudioModification* modification,
                                   const std::shared_ptr<Session>& session);

    /** Asks the ARA host to move its transport to a playback-time position in
        seconds. When resumePlayback is true the transport is stopped, moved
        and started again, because some hosts ignore a position request while
        rolling. Message thread only. Returns false when the optional ARA
        playback controller is not provided by the host.
    */
    bool requestHostPlaybackPosition (double playbackSeconds, bool resumePlayback) noexcept;

protected:
    juce::ARAAudioModification* doCreateAudioModification (juce::ARAAudioSource* audioSource,
                                                            ARA::ARAAudioModificationHostRef hostRef,
                                                            const juce::ARAAudioModification* optionalModificationToClone) noexcept override;
    juce::ARAPlaybackRenderer* doCreatePlaybackRenderer() noexcept override;
    juce::ARAEditorRenderer* doCreateEditorRenderer() noexcept override;

    bool doRestoreObjectsFromStream (juce::ARAInputStream& input,
                                     const juce::ARARestoreObjectsFilter* filter) noexcept override;
    bool doStoreObjectsToStream (juce::ARAOutputStream& output,
                                 const juce::ARAStoreObjectsFilter* filter) noexcept override;

private:
    std::vector<juce::ARAEditorRenderer*> editorRenderers;
    std::vector<StemlinePlaybackRenderer*> playbackRenderers;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemlineDocumentController)
};
} // namespace stemline
