#pragma once

#include "Engine/RenderCache.h"

namespace stemline
{
/** Identifier used for an ensemble result in manifests and status events. */
constexpr const char* ensembleModelId = "ensemble";

/** Blend amount is the share of model B in the additive mix: 0 is model A
    alone, 1 is model B alone and 0.5 is an equal blend. Like makeitdrumless,
    the weights are normalized so the blend adds up to unity gain.
*/
float clampEnsembleMix (float mix) noexcept;

/** "A 50% / B 50%" style split label shared by the UI. */
juce::String formatEnsembleSplit (float mix);

juce::String ensembleDisplayName (const juce::String& modelAName, const juce::String& modelBName);

/** Tolerance for deciding that a loaded blend already matches the target mix.
    Matches the threshold used when deciding whether a re-blend is needed.
*/
constexpr float ensembleMixTolerance = 0.0005f;

/** Inputs to evaluateEnsembleBlendState(). Every field is a plain value or a
    non-owning loaded-result pointer, so the state machine is pure and can be
    tested without a Session, UI or files (parts availability is read through
    the supplied cache's hasUsableEnsembleParts()).
*/
struct EnsembleBlendContext
{
    /** True when Ensemble is the active target mode. */
    bool ensembleSelected = false;
    /** True when the Metal backend is available to run a re-blend. */
    bool backendReady = true;
    /** True while any separation or re-blend job is running. */
    bool busy = false;
    /** True once a re-blend attempt has been spent on this exact loaded result
        and target. Suppresses automatic retry loops after a cancel or failure.
    */
    bool autoAttemptSpent = false;
    /** True when the caller attributed the most recent re-blend failure to
        this exact loaded result and target.
    */
    bool lastAttemptFailed = false;
    /** Target pair and blend amount (share of model B, 0..1). */
    juce::String targetModelAId;
    juce::String targetModelBId;
    float targetMix = 0.5f;
    /** Currently loaded result, or nullptr when nothing is rendered yet. */
    const RenderCache* loadedResult = nullptr;
};

/** Pure description of how the loaded result relates to the selected ensemble
    target. It keeps the applied/loaded pair and mix separate from the target
    pair and mix, and states which action can truthfully apply the target:
    an automatic or on-demand cached re-blend, or a full separation.
*/
struct EnsembleBlendState
{
    bool ensembleMode = false;
    bool hasLoadedResult = false;
    bool loadedIsEnsemble = false;

    /** Loaded result identity. For a non-ensemble cache only loadedModelName is
        meaningful; loadedMix/parts fields are left at their default values.
    */
    juce::String loadedModelName;
    juce::String loadedModelAId;
    juce::String loadedModelBId;
    juce::String loadedModelAName;
    juce::String loadedModelBName;
    float loadedMix = 0.5f;

    /** Normalised target identity (targetMix is clamped like clampEnsembleMix). */
    juce::String targetModelAId;
    juce::String targetModelBId;
    float targetMix = 0.5f;

    /** The loaded ensemble was blended from the target pair, in slot order. */
    bool samePair = false;
    /** The loaded ensemble uses the target pair and already matches the target mix. */
    bool targetApplied = false;
    /** A result is loaded that is not the requested blend. The loaded result
        remains what plays and what Export writes until the target is applied.
    */
    bool pending = false;
    /** The loaded ensemble still has its retained per-model parts on disk. */
    bool partsUsable = false;
    /** The loaded pair matches the target but the applied mix differs. */
    bool reblendNeeded = false;
    /** reblendNeeded and the retained model parts are usable. */
    bool reblendPossible = false;
    /** A local re-blend for this still-pending target failed; automatic retry
        is suppressed and the target needs a full recovery separation.
    */
    bool reblendFailed = false;
    /** A cached mix-only re-blend can apply the target, automatically or on
        demand. False after a failure so the primary action falls back to a
        full separation instead of repeating the same failing local write.
    */
    bool canApplyMix = false;
    /** A re-blend should be started automatically now: possible, idle, backend
        ready and no attempt spent or failed for this exact target.
    */
    bool autoReblendEligible = false;
    /** The target can only be applied by running a full separation: no result
        yet, a different pair, missing parts, a non-ensemble cache or a failed
        local re-blend.
    */
    bool separateRequired = false;
};

EnsembleBlendState evaluateEnsembleBlendState (const EnsembleBlendContext& context);

/** Additively blends the matching stems of two model results in memory. This is
    the same per-stem weighted averaging used by makeitdrumless: stems present
    in both models receive (1 - mix) * A + mix * B, and a stem produced by only
    one model passes through at unity because the weights are re-normalized.
*/
std::shared_ptr<RenderCache> blendEnsembleCaches (const RenderCache& modelA,
                                                   const RenderCache& modelB,
                                                   float mix,
                                                   juce::String& error);

/** Writes the blended stems and the top-level ensemble manifest into outputDir.
    Model results remain in parts/<modelId>. inferenceSeconds is the time spent
    running the models (preserved across mix-only re-blends). The time spent in
    this blend pass is measured and recorded in the manifest.

    Writing is a two-phase publish. A fresh outputDir (no manifest.json yet)
    receives fixed stems/<id>.wav files as before. When manifest.json already
    exists every stem is written under a unique versioned name
    (stems/<id>.<token>.wav), so the stems referenced by the current manifest
    are never overwritten. The manifest is written to a unique temp sibling and
    only atomically renamed over manifest.json at commit; before that point any
    cancellation or failure deletes the newly written stems and temp manifest
    and leaves the old generation byte-for-byte intact.

    cacheOut, when non-null, receives the fully populated in-memory result on
    success (blended audio, peaks, absolute sourceFile and part directory
    paths, elapsedSeconds = inferenceSeconds + measured blendSeconds). Callers
    do not need to reload the written result from disk.

    shouldAbort is polled during in-memory rendering, between stems, inside the
    chunked WAV writer and before the manifest temp is written and committed.
    beforeCommit is invoked once, after every new stem and the manifest temp
    are complete and immediately before the atomic manifest rename; returning
    false vetoes the commit, removes the new generation and returns false with
    error "Cancelled". Cancellation / veto leave *cacheOut untouched.
*/
bool writeEnsembleResult (const RenderCache& modelA,
                          const RenderCache& modelB,
                          float mix,
                          const juce::File& outputDir,
                          double inferenceSeconds,
                          juce::String& error,
                          std::shared_ptr<RenderCache>* cacheOut = nullptr,
                          const std::function<bool()>& shouldAbort = {},
                          const std::function<bool()>& beforeCommit = {});
} // namespace stemline
