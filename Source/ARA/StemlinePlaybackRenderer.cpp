#include "ARA/StemlinePlaybackRenderer.h"

#include "ARA/StemlineDocumentController.h"
#include "Engine/OriginalPlayback.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stemline
{
/** Reads the original ARA clip on a background thread so the editor can draw
    its waveform before any separation job exists. If the host has not enabled
    sample access yet, the read is retried until it is granted or the clip
    changes. The reader is created on the message thread by the renderer.
*/
class SourceWaveformLoader final : private juce::Thread
{
public:
    SourceWaveformLoader (std::shared_ptr<Session> sessionIn,
                          std::unique_ptr<juce::ARAAudioSourceReader> readerIn,
                          juce::uint64 tokenIn)
        : juce::Thread ("Stemline source waveform"),
          session (std::move (sessionIn)),
          reader (std::move (readerIn)),
          token (tokenIn)
    {
    }

    ~SourceWaveformLoader() override
    {
        signalThreadShouldExit();
        // Each read returns one small block, so joining is prompt. Wait without
        // a timeout so the reader is never destroyed under a live thread.
        stopThread (-1);
    }

    void launch()
    {
        startThread (juce::Thread::Priority::low);
    }

private:
    void run() override
    {
        if (reader == nullptr)
            return;
        for (;;)
        {
            if (threadShouldExit())
                return;
            if (auto overview = WaveformOverview::fromSourceReader (*reader, waveformOverviewBins,
                                                                   [this] { return threadShouldExit(); }))
            {
                session->acceptSourceWaveformPreview (token, overview);
                return;
            }
            if (threadShouldExit() || ! reader->isValid())
                return;
            // Sample access may still be disabled by the host. The ARA reader
            // picks it up on its own once the host enables access; retry.
            wait (40);
        }
    }

    std::shared_ptr<Session> session;
    std::unique_ptr<juce::ARAAudioSourceReader> reader;
    juce::uint64 token = 0;
};

StemlinePlaybackRenderer::StemlinePlaybackRenderer (ARA::PlugIn::DocumentController* documentController,
                                                    StemlineDocumentController& controller,
                                                    std::shared_ptr<Session> sessionIn)
    : juce::ARAPlaybackRenderer (documentController),
      session (std::move (sessionIn)),
      ownerController (controller)
{
    syncCache();
    refreshClipInfo();
    startTimer (90);
}

StemlinePlaybackRenderer::~StemlinePlaybackRenderer()
{
    stopTimer();
    sourceWaveformLoader.reset();
    session->clearPlaybackCursor();
    ownerController.playbackRendererDestroyed (this);
}

void StemlinePlaybackRenderer::prepareToPlay (double sampleRateIn,
                                               int maximumSamplesPerBlockIn,
                                               int numChannelsIn,
                                               juce::AudioProcessor::ProcessingPrecision,
                                               juce::ARARenderer::AlwaysNonRealtime alwaysNonRealtime)
{
    renderSampleRate = sampleRateIn;
    maximumSamplesPerBlock = juce::jmax (1, maximumSamplesPerBlockIn);
    numOutputChannels = juce::jmax (1, numChannelsIn);
    useBufferedReaders = alwaysNonRealtime == juce::ARARenderer::AlwaysNonRealtime::no;
    tempBuffer = std::make_unique<juce::AudioBuffer<float>> (numOutputChannels, maximumSamplesPerBlock);
    refreshSourceReaders();
    syncCache();
    refreshClipInfo();
}

void StemlinePlaybackRenderer::releaseResources()
{
    sourceReaders.clear();
    tempBuffer.reset();
    originalScratch.reset();
}

void StemlinePlaybackRenderer::refreshSourceReaders()
{
    sourceReaders.clear();
    originalScratch.reset();
    if (renderSampleRate <= 0.0)
        return;

    int maximumSourceChannels = 2;
    double maximumSourceRate = renderSampleRate;
    for (const auto* playbackRegion : getPlaybackRegions())
    {
        if (playbackRegion == nullptr)
            continue;
        auto* audioSource = playbackRegion->getAudioModification()->getAudioSource();
        if (audioSource == nullptr || sourceReaders.find (audioSource) != sourceReaders.end())
            continue;
        maximumSourceChannels = juce::jmax (maximumSourceChannels, static_cast<int> (audioSource->getChannelCount()));
        maximumSourceRate = juce::jmax (maximumSourceRate, audioSource->getSampleRate());

        SourceReaderEntry entry;
        auto reader = std::make_unique<juce::ARAAudioSourceReader> (audioSource);
        if (useBufferedReaders)
        {
            const auto readAhead = juce::jmax (4 * maximumSamplesPerBlock,
                                               juce::roundToInt (2.0 * renderSampleRate));
            entry.buffered = std::make_unique<juce::BufferingAudioReader> (reader.release(), *timeSliceThread, readAhead);
        }
        else
        {
            entry.direct = std::move (reader);
        }
        sourceReaders.emplace (audioSource, std::move (entry));
    }

    // Block sizes are host-supplied and the source rate is only known here on
    // the message thread, so size the Original monitor scratch once per
    // prepareToPlay. Sixteen times the output block covers common high-rate
    // sources even if the host later swaps in one with a shorter rate ratio.
    const auto ratioHeadroom = juce::jmax (16.0, maximumSourceRate / renderSampleRate);
    const auto desiredSamples = static_cast<juce::int64> (std::ceil (static_cast<double> (maximumSamplesPerBlock) * ratioHeadroom)) + 8;
    const auto capacity = static_cast<int> (juce::jlimit<juce::int64> (16, 1 << 20, desiredSamples));
    originalScratch = std::make_unique<juce::AudioBuffer<float>> (juce::jmax (1, maximumSourceChannels), capacity);
}

void StemlinePlaybackRenderer::syncCache()
{
    const auto generation = session->getCacheGeneration();
    const auto cache = session->getRenderCache();
    if (cache.get() != activeCache.load (std::memory_order_relaxed))
    {
        if (cache != nullptr)
            retainedCaches.push_back (cache);
        activeCache.store (cache.get(), std::memory_order_release);
    }
    lastCacheGeneration = generation;
}

void StemlinePlaybackRenderer::refreshClipInfo()
{
    ClipInfo info;
    info.renderSampleRate = renderSampleRate;
    std::vector<juce::ARAAudioSource*> uniqueSources;
    for (const auto* playbackRegion : getPlaybackRegions())
    {
        if (playbackRegion == nullptr)
            continue;
        auto* source = playbackRegion->getAudioModification()->getAudioSource();
        if (source != nullptr && std::find (uniqueSources.begin(), uniqueSources.end(), source) == uniqueSources.end())
            uniqueSources.push_back (source);
    }
    info.sourceCount = static_cast<int> (uniqueSources.size());
    juce::ARAAudioSource* singleSource = nullptr;
    if (info.sourceCount == 1)
    {
        auto* source = uniqueSources.front();
        info.sampleRate = source->getSampleRate();
        info.numChannels = static_cast<int> (source->getChannelCount());
        info.frameCount = source->getSampleCount();
        info.durationSeconds = info.sampleRate > 0.0 ? static_cast<double> (info.frameCount) / info.sampleRate : 0.0;
        if (info.renderSampleRate <= 0.0)
            info.renderSampleRate = info.sampleRate;
        if (const auto* name = static_cast<const char*> (source->getName()))
            info.name = juce::String::fromUTF8 (name);
        else
            info.name = "ARA audio source";
        info.valid = info.sampleRate > 0.0 && info.frameCount > 0 && info.numChannels >= 1;
        if (info.valid)
            singleSource = source;
    }
    // Time-stretch is a host timeline property: the playback region is longer
    // or shorter than its source span. Neither decoded stems nor the Original
    // monitor have a stretched render, so detect it on the message thread and
    // publish an explicit unsupported state instead of silent apparent health.
    if (info.renderSampleRate > 0.0)
    {
        for (const auto* playbackRegion : getPlaybackRegions())
        {
            if (playbackRegion == nullptr || playbackRegion->getAudioModification() == nullptr)
                continue;
            const auto* source = playbackRegion->getAudioModification()->getAudioSource();
            if (source == nullptr || source->getSampleRate() <= 0.0)
                continue;
            const auto modStart = playbackRegion->getStartInAudioModificationSamples();
            const auto modEnd = playbackRegion->getEndInAudioModificationSamples();
            const auto playbackRange = playbackRegion->getSampleRange (info.renderSampleRate, juce::ARAPlaybackRegion::IncludeHeadAndTail::no);
            if (modEnd <= modStart || playbackRange.isEmpty())
                continue;
            if (! playbackSpanMatchesSource (playbackRange, modStart, modEnd,
                                             source->getSampleRate(), info.renderSampleRate))
            {
                const auto ratio = playbackStretchRatio (playbackRange, modStart, modEnd,
                                                         source->getSampleRate(), info.renderSampleRate);
                if (! info.timeStretched || std::abs (ratio - 1.0) > std::abs (info.timeStretchRatio - 1.0))
                    info.timeStretchRatio = ratio;
                info.timeStretched = true;
            }
        }
    }
    session->setClipInfo (info);
    refreshSourceWaveformPreview (singleSource, info);
}

void StemlinePlaybackRenderer::refreshSourceWaveformPreview (juce::ARAAudioSource* source, const ClipInfo& info)
{
    SourceWaveformKey key;
    if (info.valid && source != nullptr)
    {
        key.source = source;
        key.frameCount = info.frameCount;
        key.sampleRate = info.sampleRate;
        key.numChannels = info.numChannels;
    }
    if (key == sourceWaveformKey)
        return;

    sourceWaveformLoader.reset();
    sourceWaveformKey = key;
    if (key.source == nullptr || session->getRenderCache() != nullptr)
    {
        session->clearSourceWaveformPreview();
        return;
    }

    const auto token = ++nextSourceWaveformToken;
    session->beginSourceWaveformPreview (token);
    auto reader = std::make_unique<juce::ARAAudioSourceReader> (const_cast<juce::ARAAudioSource*> (key.source));
    sourceWaveformLoader = std::make_unique<SourceWaveformLoader> (session, std::move (reader), token);
    sourceWaveformLoader->launch();
}

void StemlinePlaybackRenderer::timerCallback()
{
    syncCache();
    refreshClipInfo();
    restoreOrNotifyState();
}

void StemlinePlaybackRenderer::restoreOrNotifyState()
{
    // The plug-in keeps its settings on the primary audio modification. On a
    // freshly opened project the first tick applies restored archive state. On
    // later ticks any changed archive payload is reported to the host so that
    // it saves the new model choice, mixer settings and cached result path.
    for (const auto* region : getPlaybackRegions())
    {
        if (region == nullptr)
            continue;
        auto* modification = region->getAudioModification();
        auto* ours = dynamic_cast<StemlineAudioModification*> (modification);
        if (ours == nullptr)
            continue;
        if (! ours->hasAppliedArchiveState)
        {
            ownerController.applySavedStateIfPresent (ours, session);
            lastPersistedState = session->serialiseState();
            return;
        }
        const auto state = session->serialiseState();
        if (state != lastPersistedState)
        {
            lastPersistedState = state;
            ours->notifyContentChanged (juce::ARAContentUpdateScopes::samplesAreAffected(), true);
        }
        return;
    }
}

std::unique_ptr<juce::ARAAudioSourceReader> StemlinePlaybackRenderer::createSourceReaderForJob (juce::String& error)
{
    std::vector<juce::ARAAudioSource*> uniqueSources;
    for (const auto* playbackRegion : getPlaybackRegions())
    {
        if (playbackRegion == nullptr)
            continue;
        auto* source = playbackRegion->getAudioModification()->getAudioSource();
        if (source != nullptr && std::find (uniqueSources.begin(), uniqueSources.end(), source) == uniqueSources.end())
            uniqueSources.push_back (source);
    }
    if (uniqueSources.empty())
    {
        error = "Stemline has no ARA clip yet. Insert the plug-in on an audio item and wait for it to appear on the timeline.";
        return nullptr;
    }
    if (uniqueSources.size() > 1)
    {
        error = "This instance sees " + juce::String (static_cast<int> (uniqueSources.size()))
              + " different audio sources. The first version separates one ARA source per Stemline instance.";
        return nullptr;
    }
    auto* source = uniqueSources.front();
    if (source->getChannelCount() < 1 || source->getChannelCount() > 2)
    {
        error = "Stemline currently accepts mono or stereo ARA sources.";
        return nullptr;
    }
    if (source->getSampleCount() <= 0)
    {
        error = "The ARA audio source is empty.";
        return nullptr;
    }
    if (renderSampleRate > 0.0)
    {
        for (const auto* playbackRegion : getPlaybackRegions())
        {
            if (playbackRegion == nullptr || playbackRegion->getAudioModification() == nullptr
                || playbackRegion->getAudioModification()->getAudioSource() != source)
                continue;
            const auto modStart = playbackRegion->getStartInAudioModificationSamples();
            const auto modEnd = playbackRegion->getEndInAudioModificationSamples();
            const auto playbackRange = playbackRegion->getSampleRange (renderSampleRate, juce::ARAPlaybackRegion::IncludeHeadAndTail::no);
            if (modEnd > modStart && ! playbackRange.isEmpty()
                && ! playbackSpanMatchesSource (playbackRange, modStart, modEnd,
                                                source->getSampleRate(), renderSampleRate))
            {
                error = "Time-stretched items are not supported. Set the item playrate to 1.0 (un-stretch it), then separate or export.";
                return nullptr;
            }
        }
    }
    if (! source->isSampleAccessEnabled())
    {
        error = "The ARA host has not enabled sample access for this clip yet. Start playback once or close and reopen the plug-in, then try again.";
        return nullptr;
    }
    return std::make_unique<juce::ARAAudioSourceReader> (source);
}

bool StemlinePlaybackRenderer::renderOriginal (juce::AudioBuffer<float>& buffer,
                                                const juce::AudioPlayHead::PositionInfo& positionInfo) noexcept
{
    const auto numSamples = buffer.getNumSamples();
    const auto timeInSamples = positionInfo.getTimeInSamples().orFallback (0);
    const auto blockRange = juce::Range<juce::int64>::withStartAndLength (timeInSamples, numSamples);
    bool didRender = false;

    for (const auto* playbackRegion : getPlaybackRegions())
    {
        if (playbackRegion == nullptr)
            continue;
        const auto playbackSampleRange = playbackRegion->getSampleRange (renderSampleRate, juce::ARAPlaybackRegion::IncludeHeadAndTail::no);
        if (blockRange.getIntersectionWith (playbackSampleRange).isEmpty())
            continue;
        const auto* audioSource = playbackRegion->getAudioModification()->getAudioSource();
        if (audioSource == nullptr || originalScratch == nullptr)
            continue;
        const auto sourceRate = audioSource->getSampleRate();
        const auto sourceFrames = audioSource->getSampleCount();
        const auto sourceChannels = static_cast<int> (audioSource->getChannelCount());
        if (sourceRate <= 0.0 || sourceFrames <= 0 || sourceChannels <= 0
            || sourceChannels > originalScratch->getNumChannels())
            continue;
        const auto found = sourceReaders.find (const_cast<juce::ARAAudioSource*> (audioSource));
        if (found == sourceReaders.end() || found->second.get() == nullptr)
            continue;

        // Modification positions are in source samples, while the playback
        // range and transport block are in renderer samples. Resampling and
        // channel mapping below mirror the cached-stem monitor path instead of
        // silently dropping a 44.1 kHz / mono source on a 48 kHz stereo bus.
        const auto modificationStart = juce::jlimit<juce::int64> (0, sourceFrames, playbackRegion->getStartInAudioModificationSamples());
        const auto modificationEnd = juce::jlimit<juce::int64> (modificationStart, sourceFrames,
                                                                playbackRegion->getEndInAudioModificationSamples());
        OriginalPlaybackSegment segment;
        if (! mapOriginalPlaybackSegment (blockRange.getStart(), numSamples, playbackSampleRange,
                                          modificationStart, modificationEnd, sourceRate, renderSampleRate, segment))
            continue;
        OriginalSourceReadPlan readPlan;
        if (! planOriginalSourceRead (segment, sourceFrames, readPlan, originalScratch->getNumSamples()))
            continue;

        // Read enough surrounding source samples for Catmull-Rom. Guard slots
        // outside the source stay zero after this per-block clear.
        originalScratch->clear (0, readPlan.scratchSampleCount);
        juce::AudioBuffer<float> scratchView (originalScratch->getArrayOfWritePointers(), sourceChannels,
                                              originalScratch->getNumSamples());
        auto& reader = found->second;
        if (reader.buffered != nullptr)
            reader.buffered->setReadTimeout (0);
        if (readPlan.sourceReadCount > 0)
        {
            const auto scratchOffset = readPlan.sourceReadStart - readPlan.scratchFirstSourceSample;
            if (scratchOffset < 0 || scratchOffset + readPlan.sourceReadCount > originalScratch->getNumSamples())
                continue;
            if (! reader.get()->read (&scratchView, static_cast<int> (scratchOffset), readPlan.sourceReadCount,
                                      readPlan.sourceReadStart, true, true))
                continue;
        }

        if (! didRender)
        {
            renderOriginalStemBlock (*originalScratch, readPlan, segment, sourceChannels, buffer, false);
        }
        else
        {
            if (tempBuffer == nullptr || tempBuffer->getNumChannels() < buffer.getNumChannels()
                || tempBuffer->getNumSamples() < numSamples)
                continue;
            renderOriginalStemBlock (*originalScratch, readPlan, segment, sourceChannels, *tempBuffer, false);
            for (int channel = 0; channel < buffer.getNumChannels(); ++channel)
                buffer.addFrom (channel, segment.outputOffset, *tempBuffer, channel, segment.outputOffset,
                                segment.outputSampleCount, 1.0f);
        }
        didRender = true;
    }
    return didRender;
}

bool StemlinePlaybackRenderer::seekToClipFraction (float requestedFraction, float& appliedFraction, bool sendToHost, bool resumePlayback)
{
    if (! std::isfinite (requestedFraction))
        return false;
    bool found = false;
    double bestTime = 0.0;
    float bestFraction = 0.0f;
    double bestDistance = std::numeric_limits<double>::max();
    for (const auto* playbackRegion : getPlaybackRegions())
    {
        if (playbackRegion == nullptr)
            continue;
        const auto playbackTimeRange = playbackRegion->getTimeRange (juce::ARAPlaybackRegion::IncludeHeadAndTail::no);
        if (playbackTimeRange.isEmpty())
            continue;
        const auto* modification = playbackRegion->getAudioModification();
        if (modification == nullptr)
            continue;
        const auto* audioSource = modification->getAudioSource();
        if (audioSource == nullptr)
            continue;
        double hostSeconds = 0.0;
        float resolvedFraction = 0.0f;
        if (! sourceFractionToPlaybackTime (requestedFraction,
                                            playbackTimeRange.getStart(),
                                            playbackTimeRange.getLength(),
                                            playbackRegion->getStartInAudioModificationSamples(),
                                            playbackRegion->getEndInAudioModificationSamples(),
                                            audioSource->getSampleCount(),
                                            hostSeconds,
                                            resolvedFraction))
            continue;
        const auto distance = std::abs (static_cast<double> (resolvedFraction) - static_cast<double> (requestedFraction));
        if (! found || distance < bestDistance)
        {
            found = true;
            bestDistance = distance;
            bestTime = hostSeconds;
            bestFraction = resolvedFraction;
        }
    }
    if (! found)
        return false;
    appliedFraction = bestFraction;
    if (! sendToHost)
        return true;
    return ownerController.requestHostPlaybackPosition (bestTime, resumePlayback);
}

float StemlinePlaybackRenderer::cursorFractionForPosition (juce::int64 timeInSamples) const noexcept
{
    if (renderSampleRate <= 0.0)
        return -1.0f;
    bool foundBorder = false;
    float borderFraction = 0.0f;
    double nearestDistance = std::numeric_limits<double>::max();
    for (const auto* playbackRegion : getPlaybackRegions())
    {
        if (playbackRegion == nullptr)
            continue;
        const auto playbackSampleRange = playbackRegion->getSampleRange (renderSampleRate, juce::ARAPlaybackRegion::IncludeHeadAndTail::no);
        if (playbackSampleRange.isEmpty())
            continue;
        const auto* modification = playbackRegion->getAudioModification();
        if (modification == nullptr)
            continue;
        const auto* audioSource = modification->getAudioSource();
        if (audioSource == nullptr || audioSource->getSampleCount() <= 0)
            continue;
        const auto modStart = playbackRegion->getStartInAudioModificationSamples();
        const auto modEnd = playbackRegion->getEndInAudioModificationSamples();
        // The DAW transport leads here. Inside the region this is the exact
        // source position; before/after the clip it pins the plugin's head to
        // the left/right border while cached playback renders silence outside
        // the region. The DAW is free to keep playing other regions/tracks.
        const auto fraction = pinnedSourceFractionForPlaybackSample (timeInSamples, playbackSampleRange, modStart, modEnd,
                                                                     audioSource->getSampleCount());
        if (fraction < 0.0f)
            continue;
        // Mapping through the modification range keeps a trimmed item on the
        // right part of the full-source waveform even when the renderer rate
        // differs from the source rate.
        if (timeInSamples >= playbackSampleRange.getStart() && timeInSamples < playbackSampleRange.getEnd())
            return fraction;
        const auto distance = timeInSamples < playbackSampleRange.getStart()
            ? static_cast<double> (playbackSampleRange.getStart() - timeInSamples)
            : static_cast<double> (timeInSamples - (playbackSampleRange.getEnd() - 1));
        if (! foundBorder || distance < nearestDistance)
        {
            foundBorder = true;
            nearestDistance = distance;
            borderFraction = fraction;
        }
    }
    return foundBorder ? borderFraction : -1.0f;
}

bool StemlinePlaybackRenderer::processBlock (juce::AudioBuffer<float>& buffer,
                                              juce::AudioProcessor::Realtime,
                                              const juce::AudioPlayHead::PositionInfo& positionInfo) noexcept
{
    const auto numSamples = juce::jmin (buffer.getNumSamples(), maximumSamplesPerBlock);
    if (numSamples <= 0)
        return true;
    buffer.clear();
    const bool isPlaying = positionInfo.getIsPlaying();
    if (const auto timeInSamples = positionInfo.getTimeInSamples())
        session->reportPlaybackCursor (cursorFractionForPosition (*timeInSamples), isPlaying);
    else
        session->reportPlaybackCursor (-1.0f, false);
    if (! isPlaying)
        return true;
    if (session->isListeningToOriginal())
        return renderOriginal (buffer, positionInfo);

    const auto* cache = activeCache.load (std::memory_order_acquire);
    if (cache == nullptr)
        return renderOriginal (buffer, positionInfo);

    const auto timeInSamples = positionInfo.getTimeInSamples().orFallback (0);
    const auto blockRange = juce::Range<juce::int64>::withStartAndLength (timeInSamples, numSamples);
    const bool anySolo = session->hasAnySolo (*cache);
    const auto rate = cache->sampleRate;
    if (rate <= 0.0)
        return true;

    for (const auto* playbackRegion : getPlaybackRegions())
    {
        if (playbackRegion == nullptr)
            continue;
        const auto playbackSampleRange = playbackRegion->getSampleRange (rate, juce::ARAPlaybackRegion::IncludeHeadAndTail::no);
        const auto intersection = blockRange.getIntersectionWith (playbackSampleRange);
        if (intersection.isEmpty())
            continue;
        const auto* audioSource = playbackRegion->getAudioModification()->getAudioSource();
        if (audioSource == nullptr || audioSource->getSampleRate() <= 0.0)
            continue;

        const auto sourceRate = audioSource->getSampleRate();
        const auto modStart = playbackRegion->getStartInAudioModificationSamples();
        const auto modEnd = playbackRegion->getEndInAudioModificationSamples();
        // Do not silently play unstretched stems against host time-stretched
        // audio. The same geometry check drives the explicit UI warning.
        if (! playbackSpanMatchesSource (playbackSampleRange, modStart, modEnd, sourceRate, rate))
            continue;

        auto cachePosition = static_cast<juce::int64> (std::llround (static_cast<double> (modStart) * rate / sourceRate));
        auto destinationStart = static_cast<int> (intersection.getStart() - blockRange.getStart());
        auto count = static_cast<int> (intersection.getLength());
        cachePosition += intersection.getStart() - playbackSampleRange.getStart();
        if (cachePosition < 0)
        {
            const auto skip = static_cast<int> (juce::jmin<juce::int64> (-cachePosition, count));
            destinationStart += skip;
            count -= skip;
            cachePosition = 0;
        }
        if (count <= 0)
            continue;

        for (const auto& stem : cache->stems)
        {
            if (session->isMuted (stem.mixIndex))
                continue;
            if (anySolo && ! session->isSoloed (stem.mixIndex))
                continue;
            const auto gain = session->getGain (stem.mixIndex);
            if (gain <= 0.0f)
                continue;
            auto available = static_cast<juce::int64> (stem.audio.getNumSamples()) - cachePosition;
            if (available <= 0)
                continue;
            const auto toCopy = static_cast<int> (juce::jmin<juce::int64> (available, count));
            if (toCopy <= 0)
                continue;
            const auto sourceStart = static_cast<int> (cachePosition);
            for (int channel = 0; channel < buffer.getNumChannels(); ++channel)
                buffer.addFrom (channel, destinationStart, stem.audio, channel % stem.audio.getNumChannels(), sourceStart, toCopy, gain);
        }
    }
    return true;
}
} // namespace stemline
