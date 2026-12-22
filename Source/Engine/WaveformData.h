#pragma once

#include "Engine/RenderCache.h"

#include <functional>
#include <memory>
#include <vector>

namespace juce { class AudioFormatReader; }

namespace stemline
{
constexpr int waveformOverviewBins = 480;

/** One waveform lane. minima/maxima are normalized to the lane's own peak so
    quiet stems remain legible; UI colour comes from the canonical stem ID.
*/
struct WaveformLane
{
    juce::String id;
    std::vector<float> minima;
    std::vector<float> maxima;
};

/** Compact, immutable overview displayed above the mixer.

    Source/Partial snapshots arrive from the worker while inference runs.
    Partial envelopes contain actual MLX predictions for the accumulated
    overlap chunks; bins after coveredFraction are zero. Final snapshots are
    built from the decoded stems (and original snapshot) in the plug-in.
*/
struct WaveformOverview
{
    enum class Phase { Source, Partial, Final };

    Phase phase = Phase::Source;
    int bins = 0;
    float coveredFraction = 0.0f;
    std::vector<WaveformLane> lanes;

    /** Decode a "waveform" worker event. Returns nullptr for malformed data. */
    static std::shared_ptr<WaveformOverview> fromLiveEvent (const juce::DynamicObject& event);

    /** Build the settled view from the final stems plus the original snapshot
        saved in the job folder. Safe to call on a worker thread.
    */
    static std::shared_ptr<WaveformOverview> fromRenderCache (const RenderCache& cache);

    /** Stream the original clip from an audio reader into one peak-normalized
        "mix" lane. Only a small block is buffered, so the original waveform can
        be drawn before any separation job exists. Safe to call on a worker
        thread. Returns nullptr for an empty reader, a failed read, or when
        shouldAbort becomes true.
    */
    static std::shared_ptr<WaveformOverview> fromSourceReader (
        juce::AudioFormatReader& reader,
        int binCount = waveformOverviewBins,
        const std::function<bool()>& shouldAbort = {});

    const WaveformLane* findLane (const juce::String& id) const noexcept;
};

/** Fraction of the clip covered by the live partial prediction currently shown
    in the predicted stem lanes. Zero before the first partial snapshot or if
    the snapshot is not a partial one.

    This is the editor's progression-front position. It is derived only from
    delivered chunk coverage: elapsed time, easing timers, stage progress and
    ensemble progress are deliberately not inputs, so the front cannot travel
    ahead of the real partial envelopes it annotates. An ensemble's second
    model emits a fresh source/partial sequence; with no partial snapshot the
    front starts again at zero alongside the cleared partial lanes.
*/
float livePartialCoverageFraction (const WaveformOverview* partial) noexcept;
} // namespace stemline
