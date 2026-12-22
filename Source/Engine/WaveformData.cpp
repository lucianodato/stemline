#include "Engine/WaveformData.h"

#include "JsonUtils.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace stemline
{
namespace
{
    std::unique_ptr<juce::AudioFormatReader> openWav (const juce::File& file)
    {
        if (! file.existsAsFile())
            return nullptr;
        juce::WavAudioFormat wav;
        return std::unique_ptr<juce::AudioFormatReader> (
            wav.createReaderFor (file.createInputStream().release(), true));
    }

    WaveformLane makeLane (const juce::String& id, const juce::AudioBuffer<float>& audio, int bins)
    {
        WaveformLane lane;
        lane.id = id;
        const auto n = audio.getNumSamples();
        if (n <= 0 || bins <= 0)
            return lane;

        lane.minima.assign (static_cast<size_t> (bins), 0.0f);
        lane.maxima.assign (static_cast<size_t> (bins), 0.0f);
        for (int bin = 0; bin < bins; ++bin)
        {
            const auto start = (static_cast<juce::int64> (bin) * n) / bins;
            auto end = (static_cast<juce::int64> (bin + 1) * n) / bins;
            end = juce::jmin (end, static_cast<juce::int64> (n));
            if (end <= start)
                continue;
            float low = 0.0f;
            float high = 0.0f;
            bool first = true;
            for (int channel = 0; channel < audio.getNumChannels(); ++channel)
            {
                const auto* samples = audio.getReadPointer (channel);
                for (auto sample = start; sample < end; ++sample)
                {
                    const auto value = samples[sample];
                    if (! std::isfinite (value))
                        continue;
                    if (first)
                    {
                        low = high = value;
                        first = false;
                    }
                    else
                    {
                        low = juce::jmin (low, value);
                        high = juce::jmax (high, value);
                    }
                }
            }
            lane.minima[static_cast<size_t> (bin)] = low;
            lane.maxima[static_cast<size_t> (bin)] = high;
        }

        float peak = 0.0f;
        for (int bin = 0; bin < bins; ++bin)
            peak = juce::jmax (peak,
                               juce::jmax (std::abs (lane.minima[static_cast<size_t> (bin)]),
                                           std::abs (lane.maxima[static_cast<size_t> (bin)])));
        if (peak > 1.0e-9f)
        {
            for (int bin = 0; bin < bins; ++bin)
            {
                lane.minima[static_cast<size_t> (bin)] /= peak;
                lane.maxima[static_cast<size_t> (bin)] /= peak;
            }
        }
        return lane;
    }
}

const WaveformLane* WaveformOverview::findLane (const juce::String& id) const noexcept
{
    for (const auto& lane : lanes)
        if (lane.id == id)
            return &lane;
    return nullptr;
}

float livePartialCoverageFraction (const WaveformOverview* partial) noexcept
{
    if (partial == nullptr || partial->phase != WaveformOverview::Phase::Partial)
        return 0.0f;
    return juce::jlimit (0.0f, 1.0f, partial->coveredFraction);
}

std::shared_ptr<WaveformOverview> WaveformOverview::fromLiveEvent (const juce::DynamicObject& event)
{
    const auto phaseName = json::prop (event, "phase", {}).toString();
    const auto bins = static_cast<int> (json::prop (event, "bins", 0));
    if ((phaseName != "source" && phaseName != "partial") || bins < 1 || bins > 4096)
        return nullptr;

    auto overview = std::make_shared<WaveformOverview>();
    overview->phase = phaseName == "source" ? Phase::Source : Phase::Partial;
    overview->bins = bins;
    overview->coveredFraction = phaseName == "source"
        ? 1.0f
        : juce::jlimit (0.0f, 1.0f, static_cast<float> (json::prop (event, "coveredFraction", 0.0)));
    const auto* laneArray = json::prop (event, "lanes", {}).getArray();
    if (laneArray == nullptr || laneArray->isEmpty() || laneArray->size() > 8)
        return nullptr;

    for (const auto& item : *laneArray)
    {
        const auto id = json::prop (item, "id", {}).toString();
        const auto encoded = json::prop (item, "data", {}).toString();
        if (id.isEmpty() || encoded.isEmpty())
            return nullptr;
        // Worker envelopes use standard RFC 4648 base64. (MemoryBlock's
        // fromBase64Encoding expects JUCE's private length-dot-base64 format,
        // so decode through the standard Base64 helper instead.)
        juce::MemoryOutputStream decodedStream (static_cast<size_t> (bins) * 2);
        if (! juce::Base64::convertFromBase64 (decodedStream, encoded))
            return nullptr;
        const auto& decoded = decodedStream.getMemoryBlock();
        if (decoded.getSize() != static_cast<size_t> (bins) * 2)
            return nullptr;

        WaveformLane lane;
        lane.id = id;
        lane.minima.resize (static_cast<size_t> (bins));
        lane.maxima.resize (static_cast<size_t> (bins));
        const auto* bytes = static_cast<const unsigned char*> (decoded.getData());
        for (int bin = 0; bin < bins; ++bin)
        {
            const auto low = static_cast<signed char> (bytes[static_cast<size_t> (bin) * 2]);
            const auto high = static_cast<signed char> (bytes[static_cast<size_t> (bin) * 2 + 1]);
            lane.minima[static_cast<size_t> (bin)] = static_cast<float> (low) / 127.0f;
            lane.maxima[static_cast<size_t> (bin)] = static_cast<float> (high) / 127.0f;
        }
        overview->lanes.push_back (std::move (lane));
    }
    return overview;
}

std::shared_ptr<WaveformOverview> WaveformOverview::fromRenderCache (const RenderCache& cache)
{
    auto overview = std::make_shared<WaveformOverview>();
    overview->phase = Phase::Final;
    overview->bins = waveformOverviewBins;
    overview->coveredFraction = 1.0f;

    // Original source lane from the ARA snapshot taken for this job.
    if (auto reader = openWav (juce::File (cache.jobDir).getChildFile ("input.wav")))
    {
        if (reader->lengthInSamples > 0 && reader->lengthInSamples <= std::numeric_limits<int>::max()
            && reader->numChannels > 0 && reader->numChannels <= 2)
        {
            juce::AudioBuffer<float> original (static_cast<int> (reader->numChannels),
                                               static_cast<int> (reader->lengthInSamples));
            if (reader->read (&original, 0, original.getNumSamples(), 0, true, true))
                overview->lanes.push_back (makeLane ("mix", original, overview->bins));
        }
    }

    std::vector<const StemBuffer*> ordered;
    for (const auto& stem : cache.stems)
        ordered.push_back (&stem);
    std::sort (ordered.begin(), ordered.end(), [] (const StemBuffer* a, const StemBuffer* b)
    {
        return a->mixIndex < b->mixIndex;
    });
    for (const auto* stem : ordered)
        overview->lanes.push_back (makeLane (stem->id, stem->audio, overview->bins));
    return overview;
}

std::shared_ptr<WaveformOverview> WaveformOverview::fromSourceReader (juce::AudioFormatReader& reader,
                                                                      int binCount,
                                                                      const std::function<bool()>& shouldAbort)
{
    const auto totalFrames = reader.lengthInSamples;
    const auto numChannels = static_cast<int> (reader.numChannels);
    if (totalFrames <= 0 || binCount <= 0 || numChannels <= 0 || totalFrames > std::numeric_limits<int>::max())
        return nullptr;

    std::vector<float> lows (static_cast<size_t> (binCount), std::numeric_limits<float>::infinity());
    std::vector<float> highs (static_cast<size_t> (binCount), -std::numeric_limits<float>::infinity());

    constexpr int blockSize = 32768;
    juce::AudioBuffer<float> block (numChannels, blockSize);
    int currentBin = 0;
    const auto binEnd = [totalFrames, binCount] (int bin)
    {
        return (static_cast<juce::int64> (bin + 1) * totalFrames) / binCount;
    };

    for (juce::int64 start = 0; start < totalFrames; start += blockSize)
    {
        if (shouldAbort && shouldAbort())
            return nullptr;
        const auto count = static_cast<int> (juce::jmin<juce::int64> (blockSize, totalFrames - start));
        block.clear();
        if (! reader.read (&block, 0, count, start, true, true))
            return nullptr;

        std::vector<const float*> channelPointers;
        channelPointers.reserve (static_cast<size_t> (numChannels));
        for (int channel = 0; channel < numChannels; ++channel)
            channelPointers.push_back (block.getReadPointer (channel));

        for (int i = 0; i < count; ++i)
        {
            const auto frame = start + i;
            while (currentBin + 1 < binCount && frame >= binEnd (currentBin))
                ++currentBin;
            for (int channel = 0; channel < numChannels; ++channel)
            {
                const auto value = channelPointers[static_cast<size_t> (channel)][i];
                if (! std::isfinite (value))
                    continue;
                auto& low = lows[static_cast<size_t> (currentBin)];
                auto& high = highs[static_cast<size_t> (currentBin)];
                if (value < low)
                    low = value;
                if (value > high)
                    high = value;
            }
        }
    }

    auto overview = std::make_shared<WaveformOverview>();
    overview->phase = Phase::Source;
    overview->bins = binCount;
    overview->coveredFraction = 1.0f;
    WaveformLane lane;
    lane.id = "mix";
    lane.minima.assign (static_cast<size_t> (binCount), 0.0f);
    lane.maxima.assign (static_cast<size_t> (binCount), 0.0f);

    float peak = 0.0f;
    for (int bin = 0; bin < binCount; ++bin)
    {
        const auto index = static_cast<size_t> (bin);
        if (! std::isfinite (lows[index]) || ! std::isfinite (highs[index]))
            continue;
        lane.minima[index] = lows[index];
        lane.maxima[index] = highs[index];
        peak = juce::jmax (peak, juce::jmax (std::abs (lows[index]), std::abs (highs[index])));
    }
    if (peak > 1.0e-9f)
    {
        for (int bin = 0; bin < binCount; ++bin)
        {
            const auto index = static_cast<size_t> (bin);
            lane.minima[index] /= peak;
            lane.maxima[index] /= peak;
        }
    }
    overview->lanes.push_back (std::move (lane));
    return overview;
}
} // namespace stemline
