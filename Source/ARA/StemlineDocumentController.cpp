#include "ARA/StemlineDocumentController.h"

#include <algorithm>
#include <cmath>

namespace stemline
{
StemlineEditorRenderer::StemlineEditorRenderer (ARA::PlugIn::DocumentController* documentController,
                                                StemlineDocumentController& controller)
    : juce::ARAEditorRenderer (documentController),
      ownerController (controller)
{
}

StemlineEditorRenderer::~StemlineEditorRenderer()
{
    ownerController.editorRendererDestroyed (this);
}

StemlineAudioModification::StemlineAudioModification (juce::ARAAudioSource* audioSource,
                                                      ARA::ARAAudioModificationHostRef hostRef,
                                                      const juce::ARAAudioModification* optionalModificationToClone)
    : juce::ARAAudioModification (audioSource, hostRef, optionalModificationToClone)
{
    if (const auto* clone = dynamic_cast<const StemlineAudioModification*> (optionalModificationToClone))
        savedState = clone->savedState;
}

StemlineDocumentController::StemlineDocumentController (const ARA::PlugIn::PlugInEntry* entry,
                                                        const ARA::ARADocumentControllerHostInstance* instance)
    : juce::ARADocumentControllerSpecialisation (entry, instance)
{
}

juce::ARAAudioModification* StemlineDocumentController::doCreateAudioModification (juce::ARAAudioSource* audioSource,
                                                                                   ARA::ARAAudioModificationHostRef hostRef,
                                                                                   const juce::ARAAudioModification* optionalModificationToClone) noexcept
{
    return new StemlineAudioModification (audioSource, hostRef, optionalModificationToClone);
}

juce::ARAPlaybackRenderer* StemlineDocumentController::doCreatePlaybackRenderer() noexcept
{
    auto instanceSession = std::make_shared<Session>();
    instanceSession->initialise();
    auto* renderer = new StemlinePlaybackRenderer (getDocumentController(), *this, std::move (instanceSession));
    playbackRenderers.push_back (renderer);
    return renderer;
}

juce::ARAEditorRenderer* StemlineDocumentController::doCreateEditorRenderer() noexcept
{
    auto* renderer = new StemlineEditorRenderer (getDocumentController(), *this);
    editorRenderers.push_back (renderer);
    return renderer;
}

void StemlineDocumentController::editorRendererDestroyed (juce::ARAEditorRenderer* editor) noexcept
{
    editorRenderers.erase (std::remove (editorRenderers.begin(), editorRenderers.end(), editor), editorRenderers.end());
}

void StemlineDocumentController::playbackRendererDestroyed (StemlinePlaybackRenderer* renderer) noexcept
{
    playbackRenderers.erase (std::remove (playbackRenderers.begin(), playbackRenderers.end(), renderer), playbackRenderers.end());
}

StemlinePlaybackRenderer* StemlineDocumentController::findPlaybackRendererForEditor (juce::ARAEditorRenderer* editor) noexcept
{
    if (editor == nullptr)
        return nullptr;
    if (playbackRenderers.size() == 1)
        return playbackRenderers.front();
    const auto it = std::find (editorRenderers.begin(), editorRenderers.end(), editor);
    if (it == editorRenderers.end())
        return nullptr;
    const auto index = static_cast<size_t> (std::distance (editorRenderers.begin(), it));
    return index < playbackRenderers.size() ? playbackRenderers[index] : nullptr;
}

void StemlineDocumentController::applySavedStateIfPresent (juce::ARAAudioModification* modification,
                                                           const std::shared_ptr<Session>& session)
{
    auto* ours = dynamic_cast<StemlineAudioModification*> (modification);
    if (ours == nullptr || session == nullptr || ours->hasAppliedArchiveState)
        return;
    ours->hasAppliedArchiveState = true;
    if (ours->savedState.isNotEmpty())
        session->applySerialisedState (ours->savedState);
}

bool StemlineDocumentController::requestHostPlaybackPosition (double playbackSeconds, bool resumePlayback) noexcept
{
    if (! std::isfinite (playbackSeconds))
        return false;
    auto* documentController = getDocumentController();
    if (documentController == nullptr)
        return false;
    auto* playbackController = documentController->getHostPlaybackController();
    if (playbackController == nullptr)
        return false;
    if (resumePlayback)
        playbackController->requestStopPlayback();
    playbackController->requestSetPlaybackPosition (playbackSeconds);
    if (resumePlayback)
        playbackController->requestStartPlayback();
    return true;
}

bool StemlineDocumentController::doStoreObjectsToStream (juce::ARAOutputStream& output,
                                                         const juce::ARAStoreObjectsFilter* filter) noexcept
{
    const auto& modifications = filter->getAudioModificationsToStore<StemlineAudioModification>();
    auto* archiving = getDocumentController()->getHostArchivingController();
    if (output.writeInt64 (static_cast<juce::int64> (modifications.size())) == false)
        return false;
    for (size_t i = 0; i < modifications.size(); ++i)
    {
        const auto* modification = modifications[i];
        // Every Stemline instance has its own Session. Store the state of the
        // playback renderer bound to this audio modification, so several
        // instances on different tracks archive independently.
        juce::String state;
        if (auto* dc = getDocumentController())
        {
            for (auto* renderer : dc->getPlaybackRenderers<StemlinePlaybackRenderer>())
            {
                if (renderer == nullptr)
                    continue;
                bool ownsModification = false;
                for (const auto* region : renderer->getPlaybackRegions())
                    if (region != nullptr && region->getAudioModification() == modification)
                    {
                        ownsModification = true;
                        break;
                    }
                if (ownsModification)
                {
                    state = renderer->getSession()->serialiseState();
                    break;
                }
            }
        }
        if (! output.writeString (modification->getPersistentID())
            || ! output.writeString (state))
            return false;
        if (archiving != nullptr && ! modifications.empty())
            archiving->notifyDocumentArchivingProgress (static_cast<float> (i + 1) / static_cast<float> (modifications.size()));
    }
    return true;
}

bool StemlineDocumentController::doRestoreObjectsFromStream (juce::ARAInputStream& input,
                                                             const juce::ARARestoreObjectsFilter* filter) noexcept
{
    const auto count = input.readInt64();
    if (count < 0 || count > 1000000)
        return false;
    auto* archiving = getDocumentController()->getHostArchivingController();
    for (juce::int64 i = 0; i < count; ++i)
    {
        const auto persistentID = input.readString();
        const auto state = input.readString();
        if (input.failed())
            return false;
        if (auto* modification = filter->getAudioModificationToRestoreStateWithID<StemlineAudioModification> (persistentID.toRawUTF8()))
        {
            modification->savedState = state;
            modification->hasAppliedArchiveState = false;
        }
        if (archiving != nullptr && count > 0)
            archiving->notifyDocumentUnarchivingProgress (static_cast<float> (i + 1) / static_cast<float> (count));
    }
    return ! input.failed();
}

} // namespace stemline

const ARA::ARAFactory* JUCE_CALLTYPE createARAFactory()
{
    return juce::ARADocumentControllerSpecialisation::createARAFactory<stemline::StemlineDocumentController>();
}
