// Native unit tests for Original monitoring playback: source/renderer rate
// mapping, channel mapping, Catmull-Rom interpolation, guard handling and
// block continuity. Built only when -DSTEMLINE_BUILD_TESTS=ON; no ARA host,
// model weights or GPU are required.

#include "Engine/OriginalPlayback.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace stemline;

namespace
{
int failures = 0;

#define CHECK(condition)                                                                                    \
    do                                                                                                      \
    {                                                                                                       \
        if (! (condition))                                                                                  \
        {                                                                                                   \
            std::fprintf (stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);                     \
            ++failures;                                                                                     \
        }                                                                                                   \
    } while (false)

constexpr double pi = 3.14159265358979323846264338327950288;

bool nearlyEqual (double a, double b, double tolerance = 1.0e-9)
{
    return std::abs (a - b) <= tolerance;
}

float sineAt (double frequency, double rate, double index)
{
    return static_cast<float> (std::sin (2.0 * pi * frequency * index / rate));
}

struct MappedRead
{
    OriginalPlaybackSegment segment;
    OriginalSourceReadPlan readPlan;
    bool ok = false;
};

MappedRead mapAndPlan (juce::int64 blockStart,
                       int numSamples,
                       juce::Range<juce::int64> playbackRange,
                       juce::int64 modStart,
                       juce::int64 modEnd,
                       double sourceRate,
                       double renderRate,
                       juce::int64 sourceFrames)
{
    MappedRead result;
    result.ok = mapOriginalPlaybackSegment (blockStart, numSamples, playbackRange, modStart, modEnd,
                                            sourceRate, renderRate, result.segment)
                && planOriginalSourceRead (result.segment, sourceFrames, result.readPlan);
    return result;
}

/** Preallocates guard-padded scratch, fills source samples at their proper
    location, and renders one block through the same API as the ARA renderer. */
bool renderFakeBlock (const juce::AudioBuffer<float>& source,
                      double sourceRate,
                      double renderRate,
                      juce::Range<juce::int64> playbackRange,
                      juce::int64 modStart,
                      juce::int64 modEnd,
                      juce::int64 blockStart,
                      juce::AudioBuffer<float>& destination,
                      bool add = false)
{
    OriginalPlaybackSegment segment;
    if (! mapOriginalPlaybackSegment (blockStart, destination.getNumSamples(), playbackRange, modStart, modEnd,
                                      sourceRate, renderRate, segment))
        return false;
    OriginalSourceReadPlan plan;
    if (! planOriginalSourceRead (segment, source.getNumSamples(), plan))
        return false;

    juce::AudioBuffer<float> scratch (source.getNumChannels(), plan.scratchSampleCount);
    scratch.clear();
    const auto copyCount = juce::jmin (plan.sourceReadCount,
                                       juce::jmax (0, plan.scratchSampleCount
                                                         - static_cast<int> (plan.sourceReadStart - plan.scratchFirstSourceSample)));
    for (int channel = 0; channel < source.getNumChannels(); ++channel)
        if (copyCount > 0)
            scratch.copyFrom (channel,
                              static_cast<int> (plan.sourceReadStart - plan.scratchFirstSourceSample),
                              source, channel, static_cast<int> (plan.sourceReadStart), copyCount);
    renderOriginalStemBlock (scratch, plan, segment, source.getNumChannels(), destination, add);
    return true;
}

auto fullPlaybackRange = [] (juce::int64 renderFrames) { return juce::Range<juce::int64> { 0, renderFrames }; };

void testMappingAtRateAndChannelBoundaries()
{
    // 44.1 kHz source in a 48 kHz renderer, full clip. Halfway on the renderer
    // timeline is halfway through the source; the mapped span never runs past
    // modificationEndSample.
    const auto full44 = mapAndPlan (0, 128, fullPlaybackRange (96000), 0, 88200, 44100.0, 48000.0, 88200);
    CHECK (full44.ok);
    CHECK (full44.segment.outputOffset == 0);
    CHECK (full44.segment.outputSampleCount == 128);
    CHECK (nearlyEqual (full44.segment.firstSourceSample, 0.0));
    CHECK (nearlyEqual (full44.segment.sourceSamplesPerOutput, 44100.0 / 48000.0));

    const auto midpoint = mapAndPlan (48000, 128, fullPlaybackRange (96000), 0, 88200, 44100.0, 48000.0, 88200);
    CHECK (midpoint.ok);
    CHECK (midpoint.segment.outputOffset == 0);
    CHECK (midpoint.segment.outputSampleCount == 128);
    CHECK (nearlyEqual (midpoint.segment.firstSourceSample, 44100.0));

    // The last renderer block ends exactly at the source boundary; no sample is
    // mapped at or beyond 88200.
    const auto last = mapAndPlan (95872, 128, fullPlaybackRange (96000), 0, 88200, 44100.0, 48000.0, 88200);
    CHECK (last.ok);
    CHECK (last.segment.outputSampleCount == 128);
    const auto lastPosition = last.segment.firstSourceSample
                            + static_cast<double> (last.segment.outputSampleCount - 1) * last.segment.sourceSamplesPerOutput;
    CHECK (lastPosition < 88200.0);
    CHECK (lastPosition + last.segment.sourceSamplesPerOutput >= 88200.0 - 1.0e-6);

    // A block entirely after the region is not rendered.
    OriginalPlaybackSegment outside;
    CHECK (! mapOriginalPlaybackSegment (96000, 128, fullPlaybackRange (96000), 0, 88200, 44100.0, 48000.0, outside));
    CHECK (! mapOriginalPlaybackSegment (0, 64, juce::Range<juce::int64> { 12000, 36000 }, 0, 88200, 44100.0, 48000.0, outside));

    // Trimmed region: quarter..three-quarter of the source occupies host
    // samples 12000..36000 at 48 kHz. Blocks clip to the visible slice while
    // preserving the source offset.
    const juce::Range<juce::int64> trimmed { 12000, 36000 };
    const auto trimStart = mapAndPlan (12000, 128, trimmed, 11025, 33075, 44100.0, 48000.0, 44100);
    CHECK (trimStart.ok);
    CHECK (nearlyEqual (trimStart.segment.firstSourceSample, 11025.0));
    CHECK (nearlyEqual (trimStart.segment.sourceSamplesPerOutput, 44100.0 / 48000.0));
    const auto trimLeading = mapAndPlan (11980, 40, trimmed, 11025, 33075, 44100.0, 48000.0, 44100);
    CHECK (trimLeading.ok);
    CHECK (trimLeading.segment.outputOffset == 20);
    CHECK (trimLeading.segment.outputSampleCount == 20);
    CHECK (nearlyEqual (trimLeading.segment.firstSourceSample, 11025.0));
    const auto trimEnd = mapAndPlan (35968, 128, trimmed, 11025, 33075, 44100.0, 48000.0, 44100);
    CHECK (trimEnd.ok);
    CHECK (trimEnd.segment.outputOffset == 0);
    CHECK (trimEnd.segment.outputSampleCount == 32);
    CHECK (! mapOriginalPlaybackSegment (36000, 128, trimmed, 11025, 33075, 44100.0, 48000.0, outside));

    // A 48 kHz source in a 44.1 kHz renderer maps the other direction without
    // dropping the final renderer samples.
    const auto up44 = mapAndPlan (0, 128, fullPlaybackRange (88200), 0, 96000, 48000.0, 44100.0, 96000);
    CHECK (up44.ok);
    CHECK (nearlyEqual (up44.segment.sourceSamplesPerOutput, 48000.0 / 44100.0));
    const auto up44last = mapAndPlan (88064, 128, fullPlaybackRange (88200), 0, 96000, 48000.0, 44100.0, 96000);
    CHECK (up44last.ok);
    CHECK (up44last.segment.outputSampleCount == 128);
    const auto upLastPos = up44last.segment.firstSourceSample
                         + static_cast<double> (up44last.segment.outputSampleCount - 1) * up44last.segment.sourceSamplesPerOutput;
    CHECK (upLastPos < 96000.0);

    // Invalid geometry, rates and NaN fail closed.
    CHECK (! mapOriginalPlaybackSegment (0, 0, fullPlaybackRange (100), 0, 100, 44100.0, 48000.0, outside));
    CHECK (! mapOriginalPlaybackSegment (0, 128, {}, 0, 100, 44100.0, 48000.0, outside));
    CHECK (! mapOriginalPlaybackSegment (0, 128, fullPlaybackRange (100), 100, 100, 44100.0, 48000.0, outside));
    CHECK (! mapOriginalPlaybackSegment (0, 128, fullPlaybackRange (100), 0, 100, 0.0, 48000.0, outside));
    CHECK (! mapOriginalPlaybackSegment (0, 128, fullPlaybackRange (100), 0, 100, 44100.0, 0.0, outside));
    CHECK (! mapOriginalPlaybackSegment (0, 128, fullPlaybackRange (100), 0, 100,
                                         std::numeric_limits<double>::quiet_NaN(), 48000.0, outside));
}

void testSameRateIsSampleExact()
{
    juce::AudioBuffer<float> source (2, 32);
    for (int channel = 0; channel < 2; ++channel)
        for (int frame = 0; frame < 32; ++frame)
            source.setSample (channel, frame, static_cast<float> ((frame + 1) * (channel == 0 ? 0.125 : -0.25)));
    juce::AudioBuffer<float> destination (2, 16);
    destination.clear();
    CHECK (renderFakeBlock (source, 48000.0, 48000.0, fullPlaybackRange (32), 0, 32, 8, destination));
    for (int channel = 0; channel < 2; ++channel)
        for (int frame = 0; frame < 16; ++frame)
            CHECK (destination.getSample (channel, frame) == source.getSample (channel, frame + 8));

    // Mono source on a stereo output duplicates the source to both channels.
    juce::AudioBuffer<float> mono (1, 32);
    for (int frame = 0; frame < 32; ++frame)
        mono.setSample (0, frame, static_cast<float> (frame) * 0.03125f);
    juce::AudioBuffer<float> stereoOut (2, 32);
    stereoOut.clear();
    CHECK (renderFakeBlock (mono, 48000.0, 48000.0, fullPlaybackRange (32), 0, 32, 0, stereoOut));
    for (int frame = 0; frame < 32; ++frame)
    {
        CHECK (stereoOut.getSample (0, frame) == mono.getSample (0, frame));
        CHECK (stereoOut.getSample (1, frame) == mono.getSample (0, frame));
    }

    // Stereo source on a mono output uses the first channel, matching the
    // cached-stem mixer's channel mapping.
    source.setSample (0, 5, 0.75f);
    source.setSample (1, 5, -0.75f);
    juce::AudioBuffer<float> monoOut (1, 16);
    monoOut.clear();
    CHECK (renderFakeBlock (source, 48000.0, 48000.0, fullPlaybackRange (32), 0, 32, 0, monoOut));
    CHECK (monoOut.getSample (0, 5) == 0.75f);
}

void testResamplingIsAlignedAndFinite()
{
    // 44.1 kHz interior sine rendered at 48 kHz. The ideal 1 kHz sine sampled
    // at 48 kHz is the timing reference: interpolation must not shift it by a
    // sample or half-sample. Catmull-Rom error at this rate/frequency is small.
    constexpr int sourceFrames = 44100;
    juce::AudioBuffer<float> source (2, sourceFrames);
    for (int frame = 0; frame < sourceFrames; ++frame)
    {
        const auto value = sineAt (1000.0, 44100.0, frame);
        source.setSample (0, frame, value);
        source.setSample (1, frame, value * 0.5f);
    }
    constexpr int blockSize = 128;
    constexpr int renderFrames = 48000;
    juce::AudioBuffer<float> rendered (2, renderFrames);
    rendered.clear();
    auto worstError = 0.0;
    auto worstBoundaryError = 0.0;
    auto signalEnergy = 0.0;
    for (int start = 0; start < renderFrames; start += blockSize)
    {
        const auto count = juce::jmin (blockSize, renderFrames - start);
        juce::AudioBuffer<float> block (2, count);
        block.clear();
        const auto ok = renderFakeBlock (source, 44100.0, 48000.0, fullPlaybackRange (renderFrames),
                                         0, sourceFrames, start, block);
        CHECK (ok);
        rendered.copyFrom (0, start, block, 0, 0, count);
        rendered.copyFrom (1, start, block, 1, 0, count);
        for (int frame = 0; frame < count; ++frame)
        {
            const auto globalFrame = start + frame;
            // Leave the clip-edge interpolation guards out of the accuracy check.
            if (globalFrame < 4 || globalFrame >= renderFrames - 4)
                continue;
            const auto expected = static_cast<double> (sineAt (1000.0, 48000.0, globalFrame));
            const auto actual = static_cast<double> (block.getSample (0, frame));
            const auto error = std::abs (actual - expected);
            worstError = juce::jmax (worstError, error);
            if (frame < 2 || frame >= count - 2)
                worstBoundaryError = juce::jmax (worstBoundaryError, error);
            signalEnergy += expected * expected;
        }
        for (int channel = 0; channel < 2; ++channel)
            for (int frame = 0; frame < count; ++frame)
                CHECK (std::isfinite (block.getSample (channel, frame)));
    }
    CHECK (signalEnergy > 1000.0);
    CHECK (worstError < 0.01);
    CHECK (worstBoundaryError < 0.01);
    for (int frame = 0; frame < renderFrames; ++frame)
        CHECK (std::abs (rendered.getSample (1, frame) - rendered.getSample (0, frame) * 0.5f) < 1.0e-6f);

    // 48 kHz interior sine rendered at 44.1 kHz: downsampling maps every render
    // frame to source frame * 48000/44100, with no silent tail.
    constexpr int source48Frames = 48000;
    constexpr int render44Frames = 44100;
    juce::AudioBuffer<float> source48 (1, source48Frames);
    for (int frame = 0; frame < source48Frames; ++frame)
        source48.setSample (0, frame, sineAt (1000.0, 48000.0, frame));
    auto worstDownError = 0.0;
    auto tailPeak = 0.0f;
    for (int start = 0; start < render44Frames; start += blockSize)
    {
        const auto count = juce::jmin (blockSize, render44Frames - start);
        juce::AudioBuffer<float> block (1, count);
        block.clear();
        CHECK (renderFakeBlock (source48, 48000.0, 44100.0, fullPlaybackRange (render44Frames),
                                0, source48Frames, start, block));
        for (int frame = 0; frame < count; ++frame)
        {
            const auto globalFrame = start + frame;
            if (globalFrame < 4 || globalFrame >= render44Frames - 4)
                continue;
            const auto expected = static_cast<double> (sineAt (1000.0, 44100.0, globalFrame));
            worstDownError = juce::jmax (worstDownError, std::abs (static_cast<double> (block.getSample (0, frame)) - expected));
            if (globalFrame >= render44Frames - 256)
                tailPeak = juce::jmax (tailPeak, std::abs (block.getSample (0, frame)));
        }
    }
    CHECK (worstDownError < 0.01);
    CHECK (tailPeak > 0.2f);
}

void testGuardSamplesAndReadPlan()
{
    juce::AudioBuffer<float> source (1, 8);
    for (int frame = 0; frame < 8; ++frame)
        source.setSample (0, frame, static_cast<float> (frame + 1));

    // At the very start of the clip, Catmull-Rom's pre-roll guard is silence,
    // not stale scratch data from an earlier block.
    auto atStart = mapAndPlan (0, 8, fullPlaybackRange (8), 0, 8, 48000.0, 48000.0, 8);
    CHECK (atStart.ok);
    CHECK (atStart.segment.firstSourceSample == 0.0);
    CHECK (atStart.readPlan.scratchFirstSourceSample == -1);
    CHECK (atStart.readPlan.sourceReadStart == 0);
    CHECK (atStart.readPlan.sourceReadCount == 8);
    CHECK (atStart.readPlan.scratchSampleCount == 11);
    juce::AudioBuffer<float> scratch (1, atStart.readPlan.scratchSampleCount);
    scratch.clear();
    scratch.copyFrom (0, 1, source, 0, 0, 8);
    juce::AudioBuffer<float> out (1, 8);
    out.clear();
    renderOriginalStemBlock (scratch, atStart.readPlan, atStart.segment, 1, out, false);
    for (int frame = 0; frame < 8; ++frame)
        CHECK (out.getSample (0, frame) == source.getSample (0, frame));

    // After the source, unread guard positions stay zero: the final sample is
    // still produced from real data and no out-of-bounds memory is consumed.
    auto atEnd = mapAndPlan (0, 8, fullPlaybackRange (8), 0, 8, 48000.0, 48000.0, 8);
    CHECK (atEnd.ok);
    scratch.clear();
    scratch.copyFrom (0, 1, source, 0, 0, 8);
    for (int frame = 0; frame < 8; ++frame)
        out.setSample (0, frame, 1.5f);
    renderOriginalStemBlock (scratch, atEnd.readPlan, atEnd.segment, 1, out, true);
    for (int frame = 0; frame < 8; ++frame)
        CHECK (out.getSample (0, frame) == source.getSample (0, frame) + 1.5f);

    // A deliberately too-small scratch capacity fails closed at planning time.
    OriginalSourceReadPlan limited;
    CHECK (! planOriginalSourceRead (atStart.segment, 8, limited, 10));
    CHECK (planOriginalSourceRead (atStart.segment, 8, limited, 11));

    // Additive rendering sums into an existing buffer without overwriting the
    // samples outside the mapped segment.
    juce::AudioBuffer<float> destination (1, 10);
    destination.clear();
    destination.setSample (0, 0, 10.0f);
    destination.setSample (0, 9, 20.0f);
    CHECK (renderFakeBlock (source, 48000.0, 48000.0, juce::Range<juce::int64> { 1, 9 }, 0, 8, 0, destination, false));
    // The fake renderer writes at segment.outputOffset; destination offset 1..8
    // are copied and the surrounding guard entries stay untouched.
    CHECK (destination.getSample (0, 0) == 10.0f);
    CHECK (destination.getSample (0, 9) == 20.0f);
    CHECK (destination.getSample (0, 1) == 1.0f);
    CHECK (destination.getSample (0, 8) == 8.0f);

    // No source frames means no source read; mapped output remains silent.
    juce::AudioBuffer<float> emptyOut (1, 4);
    emptyOut.clear();
    OriginalPlaybackSegment emptySegment;
    CHECK (mapOriginalPlaybackSegment (0, 4, fullPlaybackRange (4), 0, 4, 44100.0, 44100.0, emptySegment));
    OriginalSourceReadPlan emptyPlan;
    CHECK (planOriginalSourceRead (emptySegment, 0, emptyPlan));
    CHECK (emptyPlan.sourceReadCount == 0);
    CHECK (emptyPlan.scratchSampleCount > 0);
    juce::AudioBuffer<float> silentScratch (1, emptyPlan.scratchSampleCount);
    silentScratch.clear();
    renderOriginalStemBlock (silentScratch, emptyPlan, emptySegment, 1, emptyOut, false);
    for (int frame = 0; frame < 4; ++frame)
        CHECK (emptyOut.getSample (0, frame) == 0.0f);
}

void testTimeStretchGeometryFailsClosed()
{
    // Unstretched clips of either rate direction and trimmed regions match the
    // source span within boundary rounding.
    CHECK (playbackSpanMatchesSource (fullPlaybackRange (96000), 0, 88200, 44100.0, 48000.0));
    CHECK (playbackSpanMatchesSource (fullPlaybackRange (88200), 0, 96000, 48000.0, 44100.0));
    CHECK (playbackSpanMatchesSource (juce::Range<juce::int64> { 12000, 36000 }, 11025, 33075, 44100.0, 48000.0));
    CHECK (! playbackSpanMatchesSource (juce::Range<juce::int64> { 12000, 37000 }, 11025, 33075, 44100.0, 48000.0));

    // Half-speed (playrate 0.5) stretches a 2 s/48 kHz timeline to 192000
    // renderer samples; double-speed compresses it to 48000. Both directions
    // and the corresponding trimmed region are detected.
    const auto normalRatio = playbackStretchRatio (fullPlaybackRange (96000), 0, 88200, 44100.0, 48000.0);
    CHECK (nearlyEqual (normalRatio, 1.0, 1.0e-9));
    const auto halfSpeed = playbackStretchRatio (fullPlaybackRange (192000), 0, 88200, 44100.0, 48000.0);
    const auto doubleSpeed = playbackStretchRatio (fullPlaybackRange (48000), 0, 88200, 44100.0, 48000.0);
    CHECK (nearlyEqual (halfSpeed, 2.0, 1.0e-9));
    CHECK (nearlyEqual (doubleSpeed, 0.5, 1.0e-9));
    CHECK (! playbackSpanMatchesSource (fullPlaybackRange (192000), 0, 88200, 44100.0, 48000.0));
    CHECK (! playbackSpanMatchesSource (fullPlaybackRange (48000), 0, 88200, 44100.0, 48000.0));
    // 0.9 playrate: a 5 s/48 kHz region spans ~266667 renderer samples.
    CHECK (! playbackSpanMatchesSource (fullPlaybackRange (266667), 0, 220500, 44100.0, 48000.0));
    CHECK (nearlyEqual (playbackStretchRatio (fullPlaybackRange (266667), 0, 220500, 44100.0, 48000.0),
                        266667.0 / 240000.0, 1.0e-9));
    CHECK (playbackSpanMatchesSource (fullPlaybackRange (240004), 0, 220500, 44100.0, 48000.0));
    CHECK (! playbackSpanMatchesSource (fullPlaybackRange (240005), 0, 220500, 44100.0, 48000.0));

    const juce::Range<juce::int64> stretchedTrim { 6000, 42000 };
    CHECK (! playbackSpanMatchesSource (stretchedTrim, 11025, 33075, 44100.0, 48000.0));
    CHECK (nearlyEqual (playbackStretchRatio (stretchedTrim, 11025, 33075, 44100.0, 48000.0), 1.5, 1.0e-9));

    // Four samples of boundary rounding are tolerated; five are a stretch.
    CHECK (playbackSpanMatchesSource (juce::Range<juce::int64> { 0, 96004 }, 0, 88200, 44100.0, 48000.0));
    CHECK (! playbackSpanMatchesSource (juce::Range<juce::int64> { 0, 96005 }, 0, 88200, 44100.0, 48000.0));

    // Invalid geometry fails closed rather than reporting a healthy clip.
    CHECK (! playbackSpanMatchesSource ({}, 0, 88200, 44100.0, 48000.0));
    CHECK (! playbackSpanMatchesSource (fullPlaybackRange (96000), 0, 0, 44100.0, 48000.0));
    CHECK (! playbackSpanMatchesSource (fullPlaybackRange (96000), 0, 88200, 0.0, 48000.0));
    CHECK (! playbackSpanMatchesSource (fullPlaybackRange (96000), 0, 88200, 44100.0, 0.0));
    CHECK (nearlyEqual (playbackStretchRatio ({}, 0, 88200, 44100.0, 48000.0), 1.0));

    // Original mapping refuses stretched geometry in both directions, so a
    // stale UI cannot leak wrong-speed/partial Original audio.
    OriginalPlaybackSegment segment;
    CHECK (! mapOriginalPlaybackSegment (0, 128, fullPlaybackRange (192000), 0, 88200,
                                        44100.0, 48000.0, segment));
    CHECK (! mapOriginalPlaybackSegment (0, 128, fullPlaybackRange (48000), 0, 88200,
                                        44100.0, 48000.0, segment));
    CHECK (! mapOriginalPlaybackSegment (12000, 128, stretchedTrim, 11025, 33075,
                                        44100.0, 48000.0, segment));
    CHECK (segment.outputSampleCount == 0);
}
} // namespace

int main()
{
    testMappingAtRateAndChannelBoundaries();
    testSameRateIsSampleExact();
    testResamplingIsAlignedAndFinite();
    testGuardSamplesAndReadPlan();
    testTimeStretchGeometryFailsClosed();
    if (failures == 0)
        std::printf ("All original playback tests passed.\n");
    else
        std::fprintf (stderr, "%d original playback check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
