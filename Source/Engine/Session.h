#pragma once

#include "AppPaths.h"
#include "Engine/ModelManager.h"
#include "Engine/RenderCache.h"
#include "Engine/WaveformData.h"

#include <array>
#include <atomic>
#include <memory>
#include <vector>

namespace stemline
{
enum class Phase
{
    Idle,
    Working,
    Complete,
    Failed,
    Cancelled
};

struct JobStatus
{
    Phase phase = Phase::Idle;
    float progress = 0.0f;
    bool ensemble = false;
    juce::String stage;
    juce::String message;
    juce::String errorTitle;
    juce::String errorDetail;
    juce::String jobId;
    juce::String modelId;
    juce::String modelName;
    juce::String environment;
    double elapsedSeconds = 0.0;
    /** False once a running job has crossed its irreversible commit point.
        Cancel must then be refused/disabled rather than promising to discard
        a result that is already being published.
    */
    bool cancelable = true;

    bool isBusy() const noexcept { return phase == Phase::Working; }
};

struct ClipInfo
{
    bool valid = false;
    int sourceCount = 0;
    juce::String name;
    double sampleRate = 0.0;
    int numChannels = 0;
    juce::int64 frameCount = 0;
    double durationSeconds = 0.0;
    double renderSampleRate = 0.0;
    /** Set when any ARA playback region stretches its source duration beyond
        sample-boundary rounding. Cached stems and Original monitoring have no
        unstretched audio for that timeline, so both fail closed and the UI
        shows an explicit unsupported state instead of silent apparent health.
    */
    bool timeStretched = false;
    /** Actual playback length / unstretched expected length (1.0 when normal). */
    double timeStretchRatio = 1.0;

    bool isMultipleSources() const noexcept { return sourceCount > 1; }
};

/** Additive ensemble configuration. mixAmount is the share of model B:
    0 plays only model A, 1 plays only model B, 0.5 is an equal blend.
*/
struct EnsembleSettings
{
    juce::String modelAId;
    juce::String modelBId;
    float mixAmount = 0.5f;
};

/** The ARA transport position relative to the original clip, published by the
    realtime renderer and polled by the editor. sequence advances with every
    render call so the UI can tell a live cursor from one whose host stopped
    feeding position updates.
*/
struct PlaybackCursor
{
    bool valid = false;
    bool playing = false;
    float clipFraction = 0.0f;
    juce::uint64 sequence = 0;
};

/** Maps a timeline sample that falls inside an ARA playback region to its
    0..1 position within the original source clip. Returns -1 when the sample
    is outside the region or any range is empty.
*/
float sourceFractionForPlaybackSample (juce::int64 timelineSample,
                                       juce::Range<juce::int64> playbackSampleRange,
                                       juce::int64 modificationStartSamples,
                                       juce::int64 modificationEndSamples,
                                       juce::int64 sourceSampleCount) noexcept;

/** Same in-range mapping as sourceFractionForPlaybackSample(). When the DAW
    transport is outside the region, the plugin still follows that head by
    pinning it to the nearest outer clip border: 0 before the clip, 1 after it.
    Invalid region geometry still returns -1. Out-of-range playback itself
    renders no audio for this instance because no region intersects the block.
*/
float pinnedSourceFractionForPlaybackSample (juce::int64 timelineSample,
                                             juce::Range<juce::int64> playbackSampleRange,
                                             juce::int64 modificationStartSamples,
                                             juce::int64 modificationEndSamples,
                                             juce::int64 sourceSampleCount) noexcept;

/** Reverse of sourceFractionForPlaybackSample(): maps a requested original
    clip fraction to the host's playback time in seconds for one playback
    region. A trimmed region clamps the request to its visible source range and
    reports that resolved fraction. Returns false for invalid region timing.
*/
bool sourceFractionToPlaybackTime (float clipFraction,
                                   double playbackStartSeconds,
                                   double playbackDurationSeconds,
                                   juce::int64 modificationStartSamples,
                                   juce::int64 modificationEndSamples,
                                   juce::int64 sourceSampleCount,
                                   double& playbackSeconds,
                                   float& resolvedClipFraction) noexcept;

/** Shared between a plug-in instance, its ARA renderer and its editor.

    Status and settings are protected by a light-weight mutex because the
    offline job thread writes them. Mixer controls use atomics and are read
    directly by the realtime renderer without taking a lock. The render cache is
    immutable once published; the renderer copies the shared_ptr on its timer.
*/
class Session
{
public:
    Session();
    ~Session();

    void initialise();
    BackendSettings getSettings() const;
    void setSettings (const BackendSettings& settings);

    void setClipInfo (const ClipInfo& info);
    ClipInfo getClipInfo() const;

    /** Clears the loaded result, waveforms and status for a new desktop
        document while keeping model choices and mixer defaults.
    */
    void clearResult();

    void setSelectedModelId (const juce::String& id);
    juce::String getSelectedModelId() const;

    bool isEnsembleSelected() const;
    void setEnsembleSelected (bool selected);
    EnsembleSettings getEnsembleSettings() const;
    /** Ignores unknown, ineligible or duplicate model IDs. The mix is clamped. */
    void setEnsembleSettings (const EnsembleSettings& settings);
    void setEnsembleMix (float mixAmount);
    /** Validates that both models exist, are four-stem models and differ. */
    static bool isValidEnsembleSettings (const EnsembleSettings& settings);

    void refreshModels();
    std::vector<ModelView> getModelViews() const;
    void downloadModel (const juce::String& id);
    void cancelModelDownload (const juce::String& id);
    void removeModel (const juce::String& id);
    bool isModelInstalled (const juce::String& id, juce::String* reason = nullptr) const;
    juce::File weightsFile (const ModelInfo& info) const;
    juce::File configFile (const ModelInfo& info) const;
    std::vector<ModelSourceSetting> getModelSources() const;
    bool setModelSources (const std::map<juce::String, juce::String>& requestedUrls,
                          juce::String* error = nullptr);
    bool setModelSourceUrl (const juce::String& modelId, const juce::String& url, juce::String* error = nullptr);
    bool resetModelSourceUrl (const juce::String& modelId, juce::String* error = nullptr);
    bool resetAllModelSources (juce::String* error = nullptr);

    JobStatus getStatus() const;
    void beginJob (const juce::String& jobId, const juce::String& modelId, const juce::String& modelName, bool ensembleJob = false);
    void noteEnvironment (const juce::String& jobId, const juce::String& environment);
    void reportJobProgress (const juce::String& jobId, const juce::String& stage, float progress, const juce::String& message);
    /** Publishes that the job has started its short irreversible commit. Cancel
        is disabled from this point; the job's own atomic cancellation gate is
        the authoritative race-free check.
    */
    void markJobCommitting (const juce::String& jobId);
    void completeJob (const juce::String& jobId, const std::shared_ptr<RenderCache>& cache, const juce::String& successMessage = {});
    void failJob (const juce::String& jobId, const juce::String& title, const juce::String& detail);
    void finishCancelled (const juce::String& jobId);
    void failImmediately (const juce::String& title, const juce::String& detail);

    std::shared_ptr<const RenderCache> getRenderCache() const;
    juce::uint64 getCacheGeneration() const noexcept { return cacheGeneration.load (std::memory_order_acquire); }

    /** Waveform views for the active clip. Source and Partial are streamed by
        the worker; Final is built from the last completed RenderCache. All are
        immutable snapshots so the message-thread UI can paint without locking
        while decoding.
    */
    void acceptWorkerWaveform (const juce::String& jobId, const std::shared_ptr<const WaveformOverview>& overview);
    std::shared_ptr<const WaveformOverview> getSourceWaveform() const;
    std::shared_ptr<const WaveformOverview> getPartialWaveform() const;
    std::shared_ptr<const WaveformOverview> getFinalWaveform() const;
    juce::uint64 getWaveformGeneration() const noexcept { return waveformGeneration.load (std::memory_order_acquire); }

    /** Original-clip preview streamed from the ARA source without a separation
        job. The token identifies the clip; results from a superseded clip are
        discarded by acceptSourceWaveformPreview().
    */
    void beginSourceWaveformPreview (juce::uint64 token);
    void acceptSourceWaveformPreview (juce::uint64 token, const std::shared_ptr<const WaveformOverview>& overview);
    void clearSourceWaveformPreview() noexcept;

    /** Lock-free realtime transport snapshot. The renderer is the only writer. */
    void reportPlaybackCursor (float clipFraction, bool playing) noexcept;
    void clearPlaybackCursor() noexcept;
    PlaybackCursor getPlaybackCursor() const noexcept;

    // Atomic mixer state. Index is canonicalStemIndex(id).
    float getGain (int canonicalIndex) const noexcept;
    void setGain (int canonicalIndex, float linearGain) noexcept;
    bool isMuted (int canonicalIndex) const noexcept;
    void setMuted (int canonicalIndex, bool shouldMute) noexcept;
    bool isSoloed (int canonicalIndex) const noexcept;
    void setSoloed (int canonicalIndex, bool shouldSolo) noexcept;
    bool isListeningToOriginal() const noexcept { return listenOriginal.load (std::memory_order_relaxed); }
    void setListeningToOriginal (bool shouldUseOriginal) noexcept { listenOriginal.store (shouldUseOriginal, std::memory_order_relaxed); }
    bool hasAnySolo (const RenderCache& cache) const noexcept;

    /** Persisted in the ARA archive under each audio modification's ID. */
    juce::String serialiseState() const;
    bool applySerialisedState (const juce::String& json);

    static float gainToDecibels (float linear) noexcept;
    static float decibelsToGain (float decibels) noexcept;

private:
    void publishCache (const std::shared_ptr<RenderCache>& cache);

    mutable juce::CriticalSection stateLock;
    BackendSettings settings;
    bool initialised = false;
    ClipInfo clip;
    JobStatus status;
    juce::String selectedModelId;
    bool ensembleSelected = false;
    EnsembleSettings ensembleSettings;
    std::unique_ptr<ModelManager> modelManager;

    mutable juce::CriticalSection cacheLock;
    std::shared_ptr<RenderCache> renderCache;
    std::atomic<juce::uint64> cacheGeneration { 0 };

    mutable juce::CriticalSection waveformLock;
    std::shared_ptr<const WaveformOverview> sourceWaveform;
    std::shared_ptr<const WaveformOverview> partialWaveform;
    std::shared_ptr<const WaveformOverview> finalWaveform;
    juce::uint64 sourceWaveformPreviewToken = 0;
    std::atomic<juce::uint64> waveformGeneration { 0 };

    // Single-writer seqlock: odd values mark a write in progress.
    std::atomic<juce::uint64> playbackSequence { 0 };
    std::atomic<float> playbackClipFraction { 0.0f };
    std::atomic<bool> playbackIsPlaying { false };
    std::atomic<bool> playbackValid { false };

    std::array<std::atomic<float>, numCanonicalStems> gains;
    std::array<std::atomic<bool>, numCanonicalStems> mutes;
    std::array<std::atomic<bool>, numCanonicalStems> solos;
    std::atomic<bool> listenOriginal { false };
};
} // namespace stemline
