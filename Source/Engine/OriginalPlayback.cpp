#include "Engine/OriginalPlayback.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stemline
{
namespace
{
    float catmullRom (float y0, float y1, float y2, float y3, float t) noexcept
    {
        // Catmull-Rom passes through y1 at t == 0 and y2 at t == 1, so it adds
        // no half-sample delay relative to the mapped source position.
        if (t <= 0.0f)
            return y1;
        const float t2 = t * t;
        const float t3 = t2 * t;
        return 0.5f * ((2.0f * y1) + (-y0 + y2) * t + (2.0f * y0 - 5.0f * y1 + 4.0f * y2 - y3) * t2
                       + (-y0 + 3.0f * y1 - 3.0f * y2 + y3) * t3);
    }
}

bool playbackSpanMatchesSource (juce::Range<juce::int64> playbackSampleRange,
                                juce::int64 modificationStartSamples,
                                juce::int64 modificationEndSamples,
                                double sourceSampleRate,
                                double renderSampleRate,
                                juce::int64 toleranceSamples) noexcept
{
    if (playbackSampleRange.isEmpty() || modificationEndSamples <= modificationStartSamples
        || ! std::isfinite (sourceSampleRate) || ! std::isfinite (renderSampleRate)
        || sourceSampleRate <= 0.0 || renderSampleRate <= 0.0 || toleranceSamples < 0)
        return false;
    const auto expected = static_cast<double> (modificationEndSamples - modificationStartSamples)
                          * renderSampleRate / sourceSampleRate;
    if (! std::isfinite (expected) || expected <= 0.0)
        return false;
    return std::abs (static_cast<double> (playbackSampleRange.getLength()) - expected)
           <= static_cast<double> (toleranceSamples);
}

double playbackStretchRatio (juce::Range<juce::int64> playbackSampleRange,
                             juce::int64 modificationStartSamples,
                             juce::int64 modificationEndSamples,
                             double sourceSampleRate,
                             double renderSampleRate) noexcept
{
    if (playbackSampleRange.isEmpty() || modificationEndSamples <= modificationStartSamples
        || ! std::isfinite (sourceSampleRate) || ! std::isfinite (renderSampleRate)
        || sourceSampleRate <= 0.0 || renderSampleRate <= 0.0)
        return 1.0;
    const auto expected = static_cast<double> (modificationEndSamples - modificationStartSamples)
                          * renderSampleRate / sourceSampleRate;
    if (! std::isfinite (expected) || expected <= 0.0)
        return 1.0;
    const auto ratio = static_cast<double> (playbackSampleRange.getLength()) / expected;
    return std::isfinite (ratio) && ratio > 0.0 ? ratio : 1.0;
}

bool mapOriginalPlaybackSegment (juce::int64 blockStartSample,
                                 int numSamples,
                                 juce::Range<juce::int64> playbackSampleRange,
                                 juce::int64 modificationStartSample,
                                 juce::int64 modificationEndSample,
                                 double sourceSampleRate,
                                 double renderSampleRate,
                                 OriginalPlaybackSegment& segment) noexcept
{
    segment = {};
    if (numSamples <= 0 || playbackSampleRange.isEmpty() || modificationEndSample <= modificationStartSample)
        return false;
    if (! std::isfinite (sourceSampleRate) || ! std::isfinite (renderSampleRate)
        || sourceSampleRate <= 0.0 || renderSampleRate <= 0.0)
        return false;
    // Time-stretched items have no unstretched original monitoring path.
    // Fail closed here as well as in the UI so a stale warning cannot leak
    // wrong-speed or partially silent audio.
    if (! playbackSpanMatchesSource (playbackSampleRange, modificationStartSample, modificationEndSample,
                                     sourceSampleRate, renderSampleRate))
        return false;

    const auto blockEndSample = blockStartSample + static_cast<juce::int64> (numSamples);
    const auto startSample = juce::jmax (blockStartSample, playbackSampleRange.getStart());
    const auto endSample = juce::jmin (blockEndSample, playbackSampleRange.getEnd());
    if (startSample >= endSample)
        return false;

    const auto sourceStep = sourceSampleRate / renderSampleRate;
    const auto firstSourceSample = static_cast<double> (modificationStartSample)
                                 + static_cast<double> (startSample - playbackSampleRange.getStart()) * sourceStep;
    const auto availableSourceSamples = static_cast<double> (modificationEndSample) - firstSourceSample;
    if (! (availableSourceSamples > 0.0) || ! std::isfinite (availableSourceSamples))
        return false;

    const auto totalOutputSamples = endSample - startSample;
    auto usableOutputSamples = totalOutputSamples;
    const auto sourceLimitedCount = availableSourceSamples / sourceStep;
    if (! std::isfinite (sourceLimitedCount) || sourceLimitedCount <= 0.0)
        return false;
    if (sourceLimitedCount < static_cast<double> (totalOutputSamples))
    {
        // Number of output samples whose fractional position remains strictly
        // before modificationEndSample. The tiny epsilon prevents a rounding
        // residue from creating an extra sample at an exact integer boundary.
        const auto rounded = std::ceil (sourceLimitedCount - 1.0e-9);
        if (! std::isfinite (rounded) || rounded <= 0.0)
            return false;
        usableOutputSamples = static_cast<juce::int64> (rounded);
    }

    const auto count = juce::jmin (totalOutputSamples, usableOutputSamples);
    if (count <= 0 || count > std::numeric_limits<int>::max())
        return false;

    segment.outputOffset = static_cast<int> (startSample - blockStartSample);
    segment.outputSampleCount = static_cast<int> (count);
    segment.firstSourceSample = firstSourceSample;
    segment.sourceSamplesPerOutput = sourceStep;
    return true;
}

bool planOriginalSourceRead (const OriginalPlaybackSegment& segment,
                             juce::int64 sourceSampleCount,
                             OriginalSourceReadPlan& plan,
                             int maximumScratchSamples) noexcept
{
    plan = {};
    if (segment.outputSampleCount <= 0 || sourceSampleCount < 0
        || ! std::isfinite (segment.firstSourceSample) || ! std::isfinite (segment.sourceSamplesPerOutput)
        || segment.sourceSamplesPerOutput <= 0.0)
        return false;

    const auto lastPosition = segment.firstSourceSample
                            + static_cast<double> (segment.outputSampleCount - 1) * segment.sourceSamplesPerOutput;
    if (! std::isfinite (lastPosition))
        return false;

    const auto firstBasePosition = std::floor (segment.firstSourceSample);
    const auto lastBasePosition = std::floor (lastPosition);
    // Keep all index arithmetic comfortably inside int64 and int ranges.
    constexpr double safeLimit = 4.0e15;
    if (! std::isfinite (firstBasePosition) || ! std::isfinite (lastBasePosition)
        || firstBasePosition < -safeLimit || lastBasePosition > safeLimit)
        return false;

    const auto firstBase = static_cast<juce::int64> (firstBasePosition);
    const auto lastBase = static_cast<juce::int64> (lastBasePosition);
    const auto scratchFirst = firstBase - 1; // one guard sample for Catmull-Rom
    const auto scratchLast = lastBase + 2;   // two guard samples after the base
    const auto requiredSamples = scratchLast - scratchFirst + 1;
    if (requiredSamples <= 0 || requiredSamples > std::numeric_limits<int>::max())
        return false;
    if (maximumScratchSamples > 0 && requiredSamples > maximumScratchSamples)
        return false;

    const auto readStart = juce::jmax<juce::int64> (0, scratchFirst);
    const auto readEnd = juce::jmin<juce::int64> (sourceSampleCount, scratchLast + 1);
    const auto readCount = juce::jmax<juce::int64> (0, readEnd - readStart);
    if (readCount > std::numeric_limits<int>::max())
        return false;

    plan.scratchFirstSourceSample = scratchFirst;
    plan.sourceReadStart = readStart;
    plan.sourceReadCount = static_cast<int> (readCount);
    plan.scratchSampleCount = static_cast<int> (requiredSamples);
    return true;
}

void renderOriginalStemBlock (const juce::AudioBuffer<float>& sourceScratch,
                              const OriginalSourceReadPlan& readPlan,
                              const OriginalPlaybackSegment& segment,
                              int sourceChannelCount,
                              juce::AudioBuffer<float>& destination,
                              bool addToDestination) noexcept
{
    const auto scratchSamples = sourceScratch.getNumSamples();
    const auto scratchChannels = sourceScratch.getNumChannels();
    const auto destinationChannels = destination.getNumChannels();
    const auto destinationSamples = destination.getNumSamples();
    const auto usableSourceChannels = juce::jmin (sourceChannelCount, scratchChannels);
    if (usableSourceChannels <= 0 || segment.outputSampleCount <= 0 || segment.outputOffset < 0
        || segment.outputOffset > destinationSamples - segment.outputSampleCount
        || readPlan.scratchSampleCount <= 0 || readPlan.scratchSampleCount > scratchSamples
        || ! std::isfinite (segment.firstSourceSample) || ! std::isfinite (segment.sourceSamplesPerOutput)
        || segment.sourceSamplesPerOutput <= 0.0)
        return;

    for (int destinationChannel = 0; destinationChannel < destinationChannels; ++destinationChannel)
    {
        const auto sourceChannel = destinationChannel % usableSourceChannels;
        const auto* source = sourceScratch.getReadPointer (sourceChannel);
        auto* target = destination.getWritePointer (destinationChannel) + segment.outputOffset;
        for (int i = 0; i < segment.outputSampleCount; ++i)
        {
            const auto sourcePosition = segment.firstSourceSample
                                      + static_cast<double> (i) * segment.sourceSamplesPerOutput;
            const auto basePosition = std::floor (sourcePosition);
            const auto base = static_cast<juce::int64> (basePosition);
            const auto index = base - readPlan.scratchFirstSourceSample;
            if (index < 1 || index + 2 >= scratchSamples)
            {
                if (! addToDestination)
                    target[i] = 0.0f;
                continue;
            }
            const auto fraction = static_cast<float> (sourcePosition - basePosition);
            const auto position = static_cast<int> (index);
            const auto sample = catmullRom (source[position - 1], source[position],
                                            source[position + 1], source[position + 2], fraction);
            if (addToDestination)
                target[i] += sample;
            else
                target[i] = sample;
        }
    }
}
}
