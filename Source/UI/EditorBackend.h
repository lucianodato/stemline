#pragma once

#include "Engine/RenderedMixdownLibrary.h"
#include "Engine/Session.h"

#include <juce_core/juce_core.h>
#include <memory>
#include <vector>

namespace stemline
{
/** The small surface the shared Stemline editor needs from its host.

    StemlineAudioProcessor implements it for the AU/VST3 ARA plug-in;
    StandaloneBackend implements it for the desktop app. Keeping this boundary
    narrow lets both products reuse the same track surface, model library,
    mixer and export sheet without duplicating UI code.
*/
class EditorBackend
{
public:
    struct PolledTransportCursor
    {
        bool available = false;
        bool valid = false;
        bool playing = false;
        float clipFraction = -1.0f;
    };

    virtual ~EditorBackend() = default;

    virtual std::shared_ptr<Session> getSession() const = 0;
    virtual bool isAraBound() const = 0;
    virtual bool isStandaloneDesktop() const { return false; }

    virtual void startSeparation() = 0;
    virtual bool startEnsembleReblend() = 0;
    virtual void cancelSeparation() = 0;
    virtual bool isJobRunning() const = 0;

    virtual bool exportMixdownsTo (const juce::File& destinationDirectory,
                                   const std::vector<mixdown::Recipe>& recipes,
                                   bool includeIndividualStems,
                                   std::vector<mixdown::RenderedMixdown>& renderedMixdowns,
                                   int& stemsExported,
                                   juce::String& error) = 0;
    virtual std::vector<mixdown::RenderedMixdown> getRenderedMixdowns (juce::String* notice = nullptr) = 0;
    virtual void removeRenderedMixdown (const juce::String& recipeId) = 0;
    virtual juce::File getStemDropFile (const juce::String& stemId, juce::String& error) const = 0;

    virtual bool requestSeekToClipFraction (float requestedFraction,
                                            float& appliedFraction,
                                            bool sendToHost,
                                            bool resumePlayback) = 0;
    virtual PolledTransportCursor pollTransportCursor() const = 0;

    /** Desktop-only: asks the host window to show the open-audio file chooser. */
    virtual bool requestOpenAudioFile() { return false; }
};
} // namespace stemline
