#pragma once

#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_core/juce_core.h>

namespace stemline
{
/** Sample-count tolerance when comparing an ARA playback region's visible
    length with the source span converted to renderer samples. A few samples
    cover independent host rounding at region boundaries; time-stretch changes
    the duration by orders of magnitude more.
*/
constexpr int playbackStretchToleranceSamples = 4;

/** Returns true when the playback region's length matches an unstretched
    source span at sourceSampleRate played through renderSampleRate.

    Cached stems and the Original monitor only have unstretched audio to play.
    If the host stretched the item, both paths fail closed instead of playing
    wrong-speed audio or silently going quiet with a healthy-looking UI.
    Returns false for invalid/non-finite geometry as well as a detectable
    stretch.
*/
bool playbackSpanMatchesSource (juce::Range<juce::int64> playbackSampleRange,
                                juce::int64 modificationStartSamples,
                                juce::int64 modificationEndSamples,
                                double sourceSampleRate,
                                double renderSampleRate,
                                juce::int64 toleranceSamples = playbackStretchToleranceSamples) noexcept;

/** Ratio of actual playback-region length to the unstretched length for the
    same modification span. 1.0 is unstretched; ~2.0 is a half-speed (0.5
    playrate) item; ~0.5 is double-speed. Returns 1.0 for invalid geometry or
    an empty expected span so callers can display a stable fallback.
*/
double playbackStretchRatio (juce::Range<juce::int64> playbackSampleRange,
                             juce::int64 modificationStartSamples,
                             juce::int64 modificationEndSamples,
                             double sourceSampleRate,
                             double renderSampleRate) noexcept;

/** One renderer block's worth of original-source playback after mapping a
    timeline block through an ARA playback region. Positions are in source
    samples; firstSourceSample is the exact (possibly fractional) source
    position for outputOffset. sourceSamplesPerOutput is sourceRate/renderRate.
*/
struct OriginalPlaybackSegment
{
    int outputOffset = 0;
    int outputSampleCount = 0;
    double firstSourceSample = 0.0;
    double sourceSamplesPerOutput = 1.0;
};

/** Maps a renderer timeline block onto a source playback segment.

    playbackSampleRange is the region's sample range at renderSampleRate.
    modificationStartSample/modificationEndSample are in source samples. The
    mapping is anchored at the region's playback start, so a clip beginning at
    0 s maps its first renderer sample to the first modification sample, and a
    trimmed region plays its corresponding slice. A mismatched source/render
    rate stretches the source across the region at sourceRate/renderRate.

    Returns false for invalid rates, empty/overlapping-invalid ranges, or when
    the block does not intersect playable source samples. No allocations.
*/
bool mapOriginalPlaybackSegment (juce::int64 blockStartSample,
                                 int numSamples,
                                 juce::Range<juce::int64> playbackSampleRange,
                                 juce::int64 modificationStartSample,
                                 juce::int64 modificationEndSample,
                                 double sourceSampleRate,
                                 double renderSampleRate,
                                 OriginalPlaybackSegment& segment) noexcept;

/** Describes the source frames that must be read into a scratch buffer to
    render a mapped segment.

    scratchFirstSourceSample identifies the source sample stored at scratch
    index 0. It is one sample before the first output's floor position and may
    be negative at the start of a clip. sourceReadStart/sourceReadCount are
    clamped to [0, sourceSampleCount); unread guard positions must be zero.
    scratchSampleCount is the required size of each scratch channel.
*/
struct OriginalSourceReadPlan
{
    juce::int64 scratchFirstSourceSample = 0;
    juce::int64 sourceReadStart = 0;
    int sourceReadCount = 0;
    int scratchSampleCount = 0;
};

/** Plans a bounded scratch read for a mapped segment. Returns false for
    non-finite/overflowing positions or when the required scratch channel
    would exceed the supplied capacity (zero means no limit supplied by the
    caller; the caller must still have allocated that many samples). No
    allocations.
*/
bool planOriginalSourceRead (const OriginalPlaybackSegment& segment,
                             juce::int64 sourceSampleCount,
                             OriginalSourceReadPlan& plan,
                             int maximumScratchSamples = 0) noexcept;

/** Renders a mapped original segment from a pre-read, guard-padded scratch
    buffer into destination.

    Guard positions (one source sample before the first base position and two
    after the last base position) must contain silence. Stereo source to mono
    output uses the left/first source channel, matching cached-stem playback;
    mono source to stereo output duplicates channel 0. More generally output
    channel c reads source channel c % sourceChannelCount. Catmull-Rom
    interpolation is used for fractional positions and is sample-exact at
    integer positions. When addToDestination is false, the segment's output
    span is overwritten; otherwise it is added at unity gain. No allocations
    or locks.
*/
void renderOriginalStemBlock (const juce::AudioBuffer<float>& sourceScratch,
                              const OriginalSourceReadPlan& readPlan,
                              const OriginalPlaybackSegment& segment,
                              int sourceChannelCount,
                              juce::AudioBuffer<float>& destination,
                              bool addToDestination) noexcept;
}
