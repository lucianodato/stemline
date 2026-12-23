#pragma once

#include "Engine/RenderedMixdownLibrary.h"
#include "Engine/Session.h"
#include "UI/EditorBackend.h"

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_processors_headless/utilities/ARA/juce_AudioProcessor_ARAExtensions.h>

namespace stemline
{
class StemlineDocumentController;
class StemlinePlaybackRenderer;
class SeparationJob;
class StemlineAudioProcessorEditor;

/** JUCE AudioProcessor for Stemline's AU and VST3 ARA effects.

    In an ARA host, processBlockForARA delegates to StemlinePlaybackRenderer.
    Outside ARA (or before binding), audio is passed through untouched so the
    plug-in never inserts silence into a normal insert slot.
*/
class StemlineAudioProcessor final : public juce::AudioProcessor,
                                     public juce::AudioProcessorARAExtension,
                                     public EditorBackend
{
public:
    StemlineAudioProcessor();
    ~StemlineAudioProcessor() override;

    static juce::AudioProcessor::BusesProperties getBusesProperties();

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) override;
    using juce::AudioProcessor::processBlock;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override;
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override;

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return "Default"; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    juce::AudioProcessorARAExtension* getARAClientExtensions() override { return this; }

    /** The Session shared with the bound ARA renderer, or a local fallback if
        this instance is not attached to an ARA host.
    */
    std::shared_ptr<Session> getSession() const override;
    StemlineDocumentController* getAraController() const noexcept;
    bool isAraBound() const noexcept override { return getAraController() != nullptr; }

    // All four are called on the message thread by the editor.
    void startSeparation() override;
    /** Re-blends the current ensemble cache at the Session's mix amount
        without rerunning either model. Returns false if that is not possible.
    */
    bool startEnsembleReblend() override;
    void cancelSeparation() override;
    bool isJobRunning() const noexcept override;
    bool exportStemsTo (const juce::File& destinationDirectory, juce::String& error) const;
    /** Exports the individual stems (optionally) and custom additive mixes to
        destinationDirectory. Each rendered mix is also kept under the cached
        job's exports folder and linked into its drop folder, so the returned
        records can be dragged into the DAW immediately. On success
        renderedMixdowns receives one record per recipe and stemsExported the
        number of individual stem files copied. Superseded or invalid READY
        records are pruned first; fresh records are promoted to the READY
        library only after the whole export succeeds, replacing any stored
        record with the same recipe id. A failed export leaves the remaining
        READY records as they were and makes no partial promotion.
    */
    bool exportMixdownsTo (const juce::File& destinationDirectory,
                           const std::vector<mixdown::Recipe>& recipes,
                           bool includeIndividualStems,
                           std::vector<mixdown::RenderedMixdown>& renderedMixdowns,
                           int& stemsExported,
                           juce::String& error) override;
    /** Mixdowns rendered for the current cache generation, ready to export
        again or drag. Records from an earlier result or ensemble re-blend are
        discarded automatically. A record whose cached and drag files are both
        gone is pruned without hiding the other READY rows; a missing drag link
        is recreated from a still-present cached WAV. When notice is non-null
        it is cleared, then receives a user-facing sentence if a mix was
        pruned, a drag link was recreated, or a drag link could not be
        recreated (the mix stays listed in that last case).

        Notice wording (for display in the export sheet):
          Saved mix "Drumless" was removed because its cached and drag files are both missing.
          Saved mixes "Drumless", "Bassless" were removed because their cached and drag files are both missing.
          Recreated drag file for "Drumless".
          Recreated drag files for "Drumless", "Bassless".
          Could not recreate the drag file for "Drumless"; export the mix again to restore dragging.
        Sentences are joined with a single space when several apply.
    */
    std::vector<mixdown::RenderedMixdown> getRenderedMixdowns (juce::String* notice = nullptr) override;
    /** Forgets a rendered mix and removes its cached/drop files. Copies in a
        folder the user chose for export are left untouched, as are other
        READY rows and any unrelated files. Safe when only one of the record's
        cached/drop files is still present.
    */
    void removeRenderedMixdown (const juce::String& recipeId) override;
    /** Returns a friendly-named WAV in the cached job's drop folder for a
        completed stem. The audio is linked from the cache, not re-exported,
        so native drag-and-drop can begin immediately. Returns an invalid file
        and sets error when no such stem is ready.
    */
    juce::File getStemDropFile (const juce::String& stemId, juce::String& error) const override;

    /** Requests a seek in the ARA host from the plug-in's own timeline.
        Called on the message thread by the editor while the user clicks or
        drags the playhead, ruler or source lane. appliedFraction is the
        mapped position after clamping to the clip's playback regions.
    */
    bool requestSeekToClipFraction (float requestedFraction, float& appliedFraction, bool sendToHost, bool resumePlayback) override;

    using PolledTransportCursor = EditorBackend::PolledTransportCursor;
    /** Polls host transport for a paired ARA renderer's clip mapping. */
    PolledTransportCursor pollTransportCursor() const noexcept override;

private:
    /** The PlaybackRenderer bound to this editor instance, directly or via its
        ARA editor roles when the host uses separate instances for them.
    */
    StemlinePlaybackRenderer* getBoundPlaybackRenderer() const noexcept;

    std::shared_ptr<Session> fallbackSession;
    std::unique_ptr<SeparationJob> activeJob;
    mixdown::RenderedMixdownLibrary renderedMixdownLibrary;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemlineAudioProcessor)
};
} // namespace stemline
