#pragma once

#include "Engine/Session.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_audio_processors_headless/utilities/ARA/juce_ARAPlugInInstanceRoles.h>
#include <atomic>
#include <map>
#include <memory>

namespace stemline
{
class StemlineDocumentController;
class SourceWaveformLoader;

/** Time-slice thread shared by all buffered ARA source readers in this module. */
class StemlineTimeSliceThread final : public juce::TimeSliceThread
{
public:
    StemlineTimeSliceThread() : juce::TimeSliceThread ("Stemline ARA sample reader")
    {
        startThread (juce::Thread::Priority::high);
    }
};

/** ARA renderer: plays either the original ARA source (before the first result,
    or while "Original" is engaged) or the cached stems through the live mixer.

    processBlock performs no file I/O, allocations, locks or logging. It reads a
    raw cache pointer whose pointee stays alive for the renderer's lifetime, and
    copies samples from pre-decoded stem buffers.
*/
class StemlinePlaybackRenderer final : public juce::ARAPlaybackRenderer,
                                       private juce::Timer
{
public:
    StemlinePlaybackRenderer (ARA::PlugIn::DocumentController* documentController,
                             StemlineDocumentController& controller,
                             std::shared_ptr<Session> session);
    ~StemlinePlaybackRenderer() override;

    void prepareToPlay (double sampleRateIn,
                        int maximumSamplesPerBlockIn,
                        int numChannelsIn,
                        juce::AudioProcessor::ProcessingPrecision precision,
                        juce::ARARenderer::AlwaysNonRealtime alwaysNonRealtime) override;
    void releaseResources() override;

    bool processBlock (juce::AudioBuffer<float>& buffer,
                       juce::AudioProcessor::Realtime realtime,
                       const juce::AudioPlayHead::PositionInfo& positionInfo) noexcept override;
    using juce::ARAPlaybackRenderer::processBlock;

    /** Message-thread snapshot used when starting an offline job. */
    std::unique_ptr<juce::ARAAudioSourceReader> createSourceReaderForJob (juce::String& error);

    /** Per-instance state. Each Stemline plug-in instance on a track owns one
        playback renderer and therefore one independent Session.
    */
    std::shared_ptr<Session> getSession() const noexcept { return session; }

    /** Message-thread scrub/seek. Maps an original-clip fraction to a host
        playback time and asks the ARA host to move its transport there.
        appliedFraction reports the mapped position after clamping to the
        visible playback regions. When sendToHost is false only the mapping is
        performed, which lets the editor preview a drag before throttling the
        next host request. Returns false if no region/host controller exists.
    */
    bool seekToClipFraction (float requestedFraction, float& appliedFraction, bool sendToHost, bool resumePlayback);

    /** Maps a host timeline sample to the displayed clip fraction, including
        the pinned out-of-bounds borders. Used by the processor's transport
        poll when the ARA renderer is not being called outside its regions.
    */
    float cursorFractionForHostTimeline (juce::int64 timeInSamples) const noexcept { return cursorFractionForPosition (timeInSamples); }

private:
    struct SourceReaderEntry
    {
        std::unique_ptr<juce::ARAAudioSourceReader> direct;
        std::unique_ptr<juce::BufferingAudioReader> buffered;

        juce::AudioFormatReader* get() const noexcept
        {
            return buffered != nullptr ? static_cast<juce::AudioFormatReader*> (buffered.get())
                                       : static_cast<juce::AudioFormatReader*> (direct.get());
        }
    };

    void timerCallback() override;
    void syncCache();
    void refreshClipInfo();
    void refreshSourceReaders();
    void restoreOrNotifyState();
    void refreshSourceWaveformPreview (juce::ARAAudioSource* source, const ClipInfo& info);
    float cursorFractionForPosition (juce::int64 timeInSamples) const noexcept;
    bool renderOriginal (juce::AudioBuffer<float>& buffer,
                         const juce::AudioPlayHead::PositionInfo& positionInfo) noexcept;
    std::shared_ptr<Session> session;
    StemlineDocumentController& ownerController;
    juce::String lastPersistedState;
    juce::SharedResourcePointer<StemlineTimeSliceThread> timeSliceThread;
    std::map<juce::ARAAudioSource*, SourceReaderEntry> sourceReaders;
    std::unique_ptr<juce::AudioBuffer<float>> tempBuffer;
    // Preallocated scratch for resampling the live ARA source when Original
    // monitoring or the pre-first-run monitor is active. Its guard samples are
    // zeroed per block, keeping processBlock allocation-free.
    std::unique_ptr<juce::AudioBuffer<float>> originalScratch;

    double renderSampleRate = 0.0;
    int numOutputChannels = 2;
    int maximumSamplesPerBlock = 128;
    bool useBufferedReaders = true;

    // Only replaced on the message thread. Old buffers are retained for as long
    // as this renderer can be called, so the realtime pointer is always valid.
    std::atomic<const RenderCache*> activeCache { nullptr };
    std::vector<std::shared_ptr<const RenderCache>> retainedCaches;
    juce::uint64 lastCacheGeneration = 0;

    struct SourceWaveformKey
    {
        const juce::ARAAudioSource* source = nullptr;
        juce::int64 frameCount = 0;
        double sampleRate = 0.0;
        int numChannels = 0;

        bool operator== (const SourceWaveformKey& other) const noexcept
        {
            return source == other.source && frameCount == other.frameCount
                   && juce::exactlyEqual (sampleRate, other.sampleRate) && numChannels == other.numChannels;
        }
    };
    SourceWaveformKey sourceWaveformKey;
    std::unique_ptr<SourceWaveformLoader> sourceWaveformLoader;
    juce::uint64 nextSourceWaveformToken = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemlinePlaybackRenderer)
};
} // namespace stemline
