#pragma once

#include "Engine/Session.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_core/juce_core.h>
#include <atomic>
#include <memory>

namespace stemline
{
/** One offline separation run on a background thread.

    The job snapshots the ARA audio source into a float WAV on disk (ARA hosts
    provide access through a reader rather than a filesystem path), launches the
    isolated native MLX helper (or the opt-in development Python worker), streams its JSON progress, decodes the resulting
    stems into an immutable RenderCache and publishes it on the Session.

    The source reader passed to the constructor is created on the message
    thread. Reading and destruction happen on the job thread.
*/
class SeparationJob final : public juce::Thread
{
public:
    SeparationJob (std::shared_ptr<Session> session,
                   std::unique_ptr<juce::AudioFormatReader> sourceReader,
                   ClipInfo clipInfo,
                   juce::String jobId);
    /** Runs both models of an additive ensemble on the same snapshot and
        publishes their blended stems.
    */
    SeparationJob (std::shared_ptr<Session> session,
                   std::unique_ptr<juce::AudioFormatReader> sourceReader,
                   ClipInfo clipInfo,
                   juce::String jobId,
                   EnsembleSettings ensemblePlan);
    /** Re-blends the retained per-model results of an existing ensemble cache
        at a new mix amount without running inference again.
    */
    SeparationJob (std::shared_ptr<Session> session,
                   std::shared_ptr<const RenderCache> reblendBase,
                   float reblendMix,
                   juce::String jobId);
    ~SeparationJob() override;

    void launch();

    /** Non-blocking, race-free cancellation request. Returns true only when
        the job was still in its cancellable phase; once commit has started
        this returns false and the caller must not promise a discard.
    */
    bool cancel();

    const juce::String& getId() const noexcept { return jobId; }

private:
    enum class ControlState
    {
        Running,
        Committing,
        Cancelled
    };

    void run() override;
    void runEnsemble();
    void runReblend();
    bool runEnsembleModel (const ModelInfo& info,
                           int partIndex,
                           const juce::File& partDirectory,
                           float progressBase,
                           float progressSpan,
                           int targetRate,
                           juce::int64 targetFrames,
                           juce::String& errorTitle,
                           juce::String& errorDetail,
                           bool& cancelled);
    bool exportInputToWav (const juce::File& destination, juce::String& error);
    bool writeRequest (juce::String& error);
    void handleEventLine (const juce::String& line);
    void forceKillChild();
    void fail (const juce::String& title, const juce::String& detail);
    bool isCancellationRequested() const noexcept;
    /** Atomically claims the short irreversible commit phase and publishes
        that Cancel is no longer accepted. Returns false if already cancelled.
    */
    bool beginCommit();

    std::shared_ptr<Session> session;
    std::unique_ptr<juce::AudioFormatReader> sourceReader;
    ClipInfo clip;
    juce::String jobId;
    juce::File jobDir;
    juce::File requestFile;
    juce::ChildProcess child;
    std::atomic<ControlState> controlState { ControlState::Running };
    bool sawComplete = false;
    juce::String workerError;
    juce::String workerErrorDetail;
    bool ensembleMode = false;
    EnsembleSettings ensemblePlan;
    std::shared_ptr<const RenderCache> reblendBase;
    float reblendMix = 0.5f;
};
} // namespace stemline
