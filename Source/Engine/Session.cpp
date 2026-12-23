#include "Engine/Session.h"
#include "Engine/EnsembleMixer.h"
#include "JsonUtils.h"

#include "ModelCatalog.h"

#include <cmath>

namespace stemline
{
namespace
{
    EnsembleSettings defaultEnsembleSettings()
    {
        EnsembleSettings settings;
        for (const auto& group : ModelCatalog::groups())
        {
            const auto eligible = ModelCatalog::ensembleModelsInGroup (group.id);
            if (eligible.size() >= 2)
            {
                settings.modelAId = eligible[0]->id;
                settings.modelBId = eligible[1]->id;
                break;
            }
        }
        settings.mixAmount = 0.5f;
        return settings;
    }

    /** A positive, finite duration is known; zero, negative and non-finite
        values mean the elapsed time is unknown.
    */
    double knownElapsedSeconds (double elapsedSeconds) noexcept
    {
        return std::isfinite (elapsedSeconds) && elapsedSeconds > 0.0 ? elapsedSeconds : 0.0;
    }

    /** Footer time suffix shared by fresh and restored results. Unknown
        durations omit the suffix entirely so the footer never claims a
        misleading "0.0s on Metal" for an old or unmeasured cache.
    */
    juce::String elapsedSuffix (double elapsedSeconds)
    {
        const auto known = knownElapsedSeconds (elapsedSeconds);
        return known > 0.0 ? "  /  " + juce::String (known, 1) + "s on Metal" : juce::String();
    }
}

Session::Session() : modelManager (std::make_unique<ModelManager>())
{
    ensembleSettings = defaultEnsembleSettings();
    for (int i = 0; i < numCanonicalStems; ++i)
    {
        gains[static_cast<size_t> (i)].store (1.0f, std::memory_order_relaxed);
        mutes[static_cast<size_t> (i)].store (false, std::memory_order_relaxed);
        solos[static_cast<size_t> (i)].store (false, std::memory_order_relaxed);
    }
}

Session::~Session() = default;

void Session::initialise()
{
    const juce::ScopedLock guard (stateLock);
    if (initialised)
        return;
    initialised = true;
    if (const auto* recommended = ModelCatalog::recommended())
        selectedModelId = recommended->id;
}

BackendSettings Session::getSettings() const
{
    const juce::ScopedLock guard (stateLock);
    return settings;
}

void Session::setSettings (const BackendSettings& newSettings)
{
    const juce::ScopedLock guard (stateLock);
    settings = newSettings;
}

void Session::setClipInfo (const ClipInfo& info)
{
    const juce::ScopedLock guard (stateLock);
    clip = info;
}

ClipInfo Session::getClipInfo() const
{
    const juce::ScopedLock guard (stateLock);
    return clip;
}

void Session::clearResult()
{
    {
        const juce::ScopedLock guard (stateLock);
        clip = {};
        status = {};
    }
    {
        const juce::ScopedLock guard (cacheLock);
        renderCache.reset();
    }
    {
        const juce::ScopedLock guard (waveformLock);
        sourceWaveform.reset();
        partialWaveform.reset();
        finalWaveform.reset();
        sourceWaveformPreviewToken = 0;
    }
    clearPlaybackCursor();
    waveformGeneration.fetch_add (1, std::memory_order_release);
    cacheGeneration.fetch_add (1, std::memory_order_release);
}

void Session::setSelectedModelId (const juce::String& id)
{
    if (ModelCatalog::find (id) == nullptr)
        return;
    const juce::ScopedLock guard (stateLock);
    selectedModelId = id;
}

juce::String Session::getSelectedModelId() const
{
    const juce::ScopedLock guard (stateLock);
    return selectedModelId;
}

bool Session::isEnsembleSelected() const
{
    const juce::ScopedLock guard (stateLock);
    return ensembleSelected;
}

void Session::setEnsembleSelected (bool selected)
{
    const juce::ScopedLock guard (stateLock);
    if (selected && ! isValidEnsembleSettings (ensembleSettings))
        return;
    ensembleSelected = selected;
}

EnsembleSettings Session::getEnsembleSettings() const
{
    const juce::ScopedLock guard (stateLock);
    return ensembleSettings;
}

bool Session::isValidEnsembleSettings (const EnsembleSettings& settings)
{
    if (! std::isfinite (settings.mixAmount))
        return false;
    const auto* a = ModelCatalog::find (settings.modelAId);
    const auto* b = ModelCatalog::find (settings.modelBId);
    if (a == nullptr || b == nullptr || a->id == b->id)
        return false;
    if (a->groupId != b->groupId || ! ModelCatalog::groupSupportsEnsemble (a->groupId))
        return false;
    return ModelCatalog::isEnsembleEligible (*a) && ModelCatalog::isEnsembleEligible (*b);
}

void Session::setEnsembleSettings (const EnsembleSettings& newSettings)
{
    if (! isValidEnsembleSettings (newSettings))
        return;
    const juce::ScopedLock guard (stateLock);
    ensembleSettings = newSettings;
    ensembleSettings.mixAmount = clampEnsembleMix (newSettings.mixAmount);
}

void Session::setEnsembleMix (float mixAmount)
{
    if (! std::isfinite (mixAmount))
        return;
    const juce::ScopedLock guard (stateLock);
    ensembleSettings.mixAmount = clampEnsembleMix (mixAmount);
}

void Session::refreshModels()
{
    modelManager->refresh();
    modelManager->ensureConfigs();
}

std::vector<ModelView> Session::getModelViews() const
{
    // Also self-heal a missing bundled config. The UI polls this method, so a
    // download that completed since the last paint becomes runnable at once.
    modelManager->ensureConfigs();
    modelManager->refresh();
    return modelManager->getSnapshot();
}

void Session::downloadModel (const juce::String& id)       { modelManager->download (id); }
void Session::cancelModelDownload (const juce::String& id) { modelManager->cancelDownload (id); }
void Session::removeModel (const juce::String& id)         { modelManager->remove (id); }
bool Session::isModelInstalled (const juce::String& id, juce::String* reason) const { return modelManager->isInstalled (id, reason); }
juce::File Session::weightsFile (const ModelInfo& info) const { return modelManager->weightsFile (info); }
juce::File Session::configFile (const ModelInfo& info) const { return modelManager->configFile (info); }
std::vector<ModelSourceSetting> Session::getModelSources() const { return modelManager->getModelSources(); }
bool Session::setModelSources (const std::map<juce::String, juce::String>& requestedUrls, juce::String* error)
{
    return modelManager->setModelSources (requestedUrls, error);
}
bool Session::setModelSourceUrl (const juce::String& modelId, const juce::String& url, juce::String* error)
{
    return modelManager->setModelSourceUrl (modelId, url, error);
}
bool Session::resetModelSourceUrl (const juce::String& modelId, juce::String* error)
{
    return modelManager->resetModelSourceUrl (modelId, error);
}
bool Session::resetAllModelSources (juce::String* error) { return modelManager->resetAllModelSources (error); }

JobStatus Session::getStatus() const
{
    const juce::ScopedLock guard (stateLock);
    return status;
}

void Session::beginJob (const juce::String& jobId, const juce::String& modelId, const juce::String& modelName, bool ensembleJob)
{
    const juce::ScopedLock guard (stateLock);
    status = {};
    status.phase = Phase::Working;
    status.progress = 0.02f;
    status.ensemble = ensembleJob;
    status.stage = "preparing";
    status.message = "Preparing clip for Metal";
    status.jobId = jobId;
    status.modelId = modelId;
    status.modelName = modelName;
    if (! ensembleJob && ModelCatalog::find (modelId) != nullptr)
        selectedModelId = modelId;
    {
        const juce::ScopedLock waveformGuard (waveformLock);
        partialWaveform.reset();
    }
    waveformGeneration.fetch_add (1, std::memory_order_release);
}

void Session::noteEnvironment (const juce::String& jobId, const juce::String& environment)
{
    const juce::ScopedLock guard (stateLock);
    if (status.jobId == jobId)
        status.environment = environment;
}

void Session::reportJobProgress (const juce::String& jobId, const juce::String& stage, float progress, const juce::String& message)
{
    const juce::ScopedLock guard (stateLock);
    if (status.jobId != jobId || status.phase != Phase::Working)
        return;
    status.stage = stage;
    status.progress = juce::jlimit (0.0f, 1.0f, progress);
    status.message = message;
}

void Session::markJobCommitting (const juce::String& jobId)
{
    const juce::ScopedLock guard (stateLock);
    if (status.jobId != jobId || status.phase != Phase::Working)
        return;
    status.cancelable = false;
    status.stage = "committing";
    status.progress = juce::jmax (status.progress, 0.997f);
    status.message = "Finalizing result...";
}

void Session::publishCache (const std::shared_ptr<RenderCache>& cache)
{
    // Build the settled waveform before publishing the cache so the UI never
    // observes new audio paired with an old overview for the duration of the
    // envelope pass.
    std::shared_ptr<const WaveformOverview> finalOverview;
    if (cache != nullptr)
        finalOverview = WaveformOverview::fromRenderCache (*cache);
    {
        const juce::ScopedLock guard (cacheLock);
        renderCache = cache;
    }
    {
        const juce::ScopedLock guard (waveformLock);
        finalWaveform = std::move (finalOverview);
        sourceWaveform.reset();
        partialWaveform.reset();
    }
    waveformGeneration.fetch_add (1, std::memory_order_release);
    cacheGeneration.fetch_add (1, std::memory_order_release);
}

void Session::completeJob (const juce::String& jobId, const std::shared_ptr<RenderCache>& cache, const juce::String& successMessage)
{
    publishCache (cache);
    const juce::ScopedLock guard (stateLock);
    if (status.jobId != jobId)
        return;
    status.phase = Phase::Complete;
    status.stage = "complete";
    status.progress = 1.0f;
    status.cancelable = false;
    const auto elapsedSeconds = knownElapsedSeconds (cache != nullptr ? cache->elapsedSeconds : 0.0);
    status.elapsedSeconds = elapsedSeconds;
    if (successMessage.isNotEmpty())
        status.message = successMessage;
    else
        status.message = "Stems ready" + elapsedSuffix (elapsedSeconds);
    status.errorTitle = {};
    status.errorDetail = {};
}

void Session::failJob (const juce::String& jobId, const juce::String& title, const juce::String& detail)
{
    const juce::ScopedLock guard (stateLock);
    if (status.jobId != jobId)
        return;
    {
        const juce::ScopedLock waveformGuard (waveformLock);
        partialWaveform.reset();
    }
    waveformGeneration.fetch_add (1, std::memory_order_release);
    status.phase = Phase::Failed;
    status.stage = "failed";
    status.cancelable = false;
    status.message = title;
    status.errorTitle = title;
    status.errorDetail = detail;
}

void Session::finishCancelled (const juce::String& jobId)
{
    const juce::ScopedLock guard (stateLock);
    if (status.jobId != jobId)
        return;
    {
        const juce::ScopedLock waveformGuard (waveformLock);
        partialWaveform.reset();
    }
    waveformGeneration.fetch_add (1, std::memory_order_release);
    status.phase = Phase::Cancelled;
    status.stage = "cancelled";
    status.cancelable = false;
    status.message = "Separation cancelled";
    status.errorTitle = {};
    status.errorDetail = {};
}

void Session::failImmediately (const juce::String& title, const juce::String& detail)
{
    const juce::ScopedLock guard (stateLock);
    {
        const juce::ScopedLock waveformGuard (waveformLock);
        partialWaveform.reset();
    }
    waveformGeneration.fetch_add (1, std::memory_order_release);
    status = {};
    status.phase = Phase::Failed;
    status.stage = "failed";
    status.message = title;
    status.errorTitle = title;
    status.errorDetail = detail;
    status.jobId = {};
}

std::shared_ptr<const RenderCache> Session::getRenderCache() const
{
    const juce::ScopedLock guard (cacheLock);
    return renderCache;
}

void Session::acceptWorkerWaveform (const juce::String& jobId, const std::shared_ptr<const WaveformOverview>& overview)
{
    if (overview == nullptr || overview->bins <= 0)
        return;
    {
        const juce::ScopedLock guard (stateLock);
        if (status.jobId != jobId || status.phase != Phase::Working)
            return;
    }
    {
        const juce::ScopedLock guard (waveformLock);
        if (overview->phase == WaveformOverview::Phase::Source)
        {
            sourceWaveform = overview;
            partialWaveform.reset();
        }
        else if (overview->phase == WaveformOverview::Phase::Partial)
        {
            partialWaveform = overview;
        }
        else
        {
            return;
        }
    }
    waveformGeneration.fetch_add (1, std::memory_order_release);
}

std::shared_ptr<const WaveformOverview> Session::getSourceWaveform() const
{
    const juce::ScopedLock guard (waveformLock);
    return sourceWaveform;
}

std::shared_ptr<const WaveformOverview> Session::getPartialWaveform() const
{
    const juce::ScopedLock guard (waveformLock);
    return partialWaveform;
}

std::shared_ptr<const WaveformOverview> Session::getFinalWaveform() const
{
    const juce::ScopedLock guard (waveformLock);
    return finalWaveform;
}

void Session::beginSourceWaveformPreview (juce::uint64 token)
{
    if (token == 0)
    {
        clearSourceWaveformPreview();
        return;
    }
    bool changed = false;
    {
        const juce::ScopedLock guard (waveformLock);
        changed = sourceWaveformPreviewToken != token;
        sourceWaveformPreviewToken = token;
        if (changed)
            sourceWaveform.reset();
    }
    if (changed)
        waveformGeneration.fetch_add (1, std::memory_order_release);
}

void Session::acceptSourceWaveformPreview (juce::uint64 token, const std::shared_ptr<const WaveformOverview>& overview)
{
    if (token == 0 || overview == nullptr || overview->phase != WaveformOverview::Phase::Source || overview->bins <= 0)
        return;
    bool accepted = false;
    {
        const juce::ScopedLock guard (waveformLock);
        if (sourceWaveformPreviewToken == token)
        {
            sourceWaveform = overview;
            accepted = true;
        }
    }
    if (accepted)
        waveformGeneration.fetch_add (1, std::memory_order_release);
}

void Session::clearSourceWaveformPreview() noexcept
{
    bool changed = false;
    {
        const juce::ScopedLock guard (waveformLock);
        changed = sourceWaveformPreviewToken != 0 || sourceWaveform != nullptr;
        sourceWaveformPreviewToken = 0;
        sourceWaveform.reset();
    }
    if (changed)
        waveformGeneration.fetch_add (1, std::memory_order_release);
}

void Session::reportPlaybackCursor (float clipFraction, bool playing) noexcept
{
    const bool valid = std::isfinite (clipFraction) && clipFraction >= 0.0f && clipFraction <= 1.0f;
    const auto sequence = playbackSequence.load (std::memory_order_relaxed);
    playbackSequence.store (sequence + 1, std::memory_order_relaxed);
    playbackClipFraction.store (valid ? clipFraction : 0.0f, std::memory_order_relaxed);
    playbackIsPlaying.store (playing, std::memory_order_relaxed);
    playbackValid.store (valid, std::memory_order_relaxed);
    playbackSequence.store (sequence + 2, std::memory_order_release);
}

void Session::clearPlaybackCursor() noexcept
{
    reportPlaybackCursor (-1.0f, false);
}

float sourceFractionForPlaybackSample (juce::int64 timelineSample,
                                       juce::Range<juce::int64> playbackSampleRange,
                                       juce::int64 modificationStartSamples,
                                       juce::int64 modificationEndSamples,
                                       juce::int64 sourceSampleCount) noexcept
{
    if (sourceSampleCount <= 0 || playbackSampleRange.isEmpty()
        || modificationEndSamples <= modificationStartSamples)
        return -1.0f;
    if (timelineSample < playbackSampleRange.getStart() || timelineSample >= playbackSampleRange.getEnd())
        return -1.0f;
    const auto offset = static_cast<double> (timelineSample - playbackSampleRange.getStart())
                        / static_cast<double> (playbackSampleRange.getLength());
    const auto modificationPosition = static_cast<double> (modificationStartSamples)
                                      + offset * static_cast<double> (modificationEndSamples - modificationStartSamples);
    const auto fraction = modificationPosition / static_cast<double> (sourceSampleCount);
    if (fraction < 0.0 || fraction > 1.0)
        return -1.0f;
    return static_cast<float> (fraction);
}

float pinnedSourceFractionForPlaybackSample (juce::int64 timelineSample,
                                             juce::Range<juce::int64> playbackSampleRange,
                                             juce::int64 modificationStartSamples,
                                             juce::int64 modificationEndSamples,
                                             juce::int64 sourceSampleCount) noexcept
{
    const auto inRange = sourceFractionForPlaybackSample (timelineSample, playbackSampleRange,
                                                          modificationStartSamples, modificationEndSamples,
                                                          sourceSampleCount);
    if (inRange >= 0.0f)
        return inRange;
    if (sourceSampleCount <= 0 || playbackSampleRange.isEmpty()
        || modificationEndSamples <= modificationStartSamples)
        return -1.0f;
    return timelineSample < playbackSampleRange.getStart() ? 0.0f : 1.0f;
}

bool sourceFractionToPlaybackTime (float clipFraction,
                                   double playbackStartSeconds,
                                   double playbackDurationSeconds,
                                   juce::int64 modificationStartSamples,
                                   juce::int64 modificationEndSamples,
                                   juce::int64 sourceSampleCount,
                                   double& playbackSeconds,
                                   float& resolvedClipFraction) noexcept
{
    if (! std::isfinite (clipFraction) || ! std::isfinite (playbackStartSeconds)
        || ! std::isfinite (playbackDurationSeconds) || playbackDurationSeconds <= 0.0
        || sourceSampleCount <= 0 || modificationEndSamples <= modificationStartSamples)
        return false;

    const auto sourceSamples = static_cast<double> (sourceSampleCount);
    const auto visibleStart = static_cast<double> (modificationStartSamples) / sourceSamples;
    const auto visibleEnd = static_cast<double> (modificationEndSamples) / sourceSamples;
    if (visibleEnd <= 0.0 || visibleStart >= 1.0)
        return false;
    const auto clampedVisibleStart = juce::jlimit (0.0, 1.0, visibleStart);
    const auto clampedVisibleEnd = juce::jlimit (0.0, 1.0, visibleEnd);
    const auto requested = juce::jlimit (0.0, 1.0, static_cast<double> (clipFraction));
    const auto resolved = juce::jlimit (clampedVisibleStart, clampedVisibleEnd, requested);
    const auto modificationPosition = resolved * sourceSamples;
    const auto offset = (modificationPosition - static_cast<double> (modificationStartSamples))
                        / static_cast<double> (modificationEndSamples - modificationStartSamples);
    playbackSeconds = playbackStartSeconds + juce::jlimit (0.0, 1.0, offset) * playbackDurationSeconds;
    resolvedClipFraction = static_cast<float> (resolved);
    return std::isfinite (playbackSeconds);
}

PlaybackCursor Session::getPlaybackCursor() const noexcept
{
    for (int attempt = 0; attempt < 64; ++attempt)
    {
        const auto before = playbackSequence.load (std::memory_order_acquire);
        if ((before & 1u) != 0)
            continue;
        PlaybackCursor cursor;
        cursor.valid = playbackValid.load (std::memory_order_relaxed);
        cursor.playing = playbackIsPlaying.load (std::memory_order_relaxed);
        cursor.clipFraction = playbackClipFraction.load (std::memory_order_relaxed);
        cursor.sequence = before;
        const auto after = playbackSequence.load (std::memory_order_acquire);
        if (before == after)
        {
            if (! cursor.valid)
                cursor.clipFraction = 0.0f;
            return cursor;
        }
    }
    return {};
}

float Session::getGain (int canonicalIndex) const noexcept
{
    if (! juce::isPositiveAndBelow (canonicalIndex, numCanonicalStems))
        return 1.0f;
    return gains[static_cast<size_t> (canonicalIndex)].load (std::memory_order_relaxed);
}

void Session::setGain (int canonicalIndex, float linearGain) noexcept
{
    if (juce::isPositiveAndBelow (canonicalIndex, numCanonicalStems))
        gains[static_cast<size_t> (canonicalIndex)].store (juce::jlimit (0.0f, 4.0f, linearGain), std::memory_order_relaxed);
}

bool Session::isMuted (int canonicalIndex) const noexcept
{
    return juce::isPositiveAndBelow (canonicalIndex, numCanonicalStems)
        && mutes[static_cast<size_t> (canonicalIndex)].load (std::memory_order_relaxed);
}

void Session::setMuted (int canonicalIndex, bool shouldMute) noexcept
{
    if (juce::isPositiveAndBelow (canonicalIndex, numCanonicalStems))
        mutes[static_cast<size_t> (canonicalIndex)].store (shouldMute, std::memory_order_relaxed);
}

bool Session::isSoloed (int canonicalIndex) const noexcept
{
    return juce::isPositiveAndBelow (canonicalIndex, numCanonicalStems)
        && solos[static_cast<size_t> (canonicalIndex)].load (std::memory_order_relaxed);
}

void Session::setSoloed (int canonicalIndex, bool shouldSolo) noexcept
{
    if (juce::isPositiveAndBelow (canonicalIndex, numCanonicalStems))
        solos[static_cast<size_t> (canonicalIndex)].store (shouldSolo, std::memory_order_relaxed);
}

bool Session::hasAnySolo (const RenderCache& cache) const noexcept
{
    for (const auto& stem : cache.stems)
        if (isSoloed (stem.mixIndex))
            return true;
    return false;
}

float Session::gainToDecibels (float linear) noexcept
{
    return linear <= 1.0e-5f ? -120.0f : 20.0f * std::log10 (linear);
}

float Session::decibelsToGain (float decibels) noexcept
{
    return decibels <= -59.9f ? 0.0f : std::pow (10.0f, decibels / 20.0f);
}

juce::String Session::serialiseState() const
{
    auto* root = new juce::DynamicObject();
    root->setProperty ("archiveSchema", 1);
    root->setProperty ("selectedModelId", getSelectedModelId());
    root->setProperty ("listenOriginal", isListeningToOriginal());
    root->setProperty ("ensembleSelected", isEnsembleSelected());
    if (const auto cache = getRenderCache())
        root->setProperty ("cacheJobDirectory", cache->jobDir);

    const auto ensemble = getEnsembleSettings();
    auto* ensembleObject = new juce::DynamicObject();
    ensembleObject->setProperty ("modelAId", ensemble.modelAId);
    ensembleObject->setProperty ("modelBId", ensemble.modelBId);
    ensembleObject->setProperty ("mixAmount", static_cast<double> (ensemble.mixAmount));
    root->setProperty ("ensemble", juce::var (ensembleObject));

    auto* mixer = new juce::DynamicObject();
    for (int i = 0; i < numCanonicalStems; ++i)
    {
        auto* channel = new juce::DynamicObject();
        channel->setProperty ("gain", getGain (i));
        channel->setProperty ("mute", isMuted (i));
        channel->setProperty ("solo", isSoloed (i));
        mixer->setProperty (canonicalStemId (i), juce::var (channel));
    }
    root->setProperty ("mixer", juce::var (mixer));
    return juce::JSON::toString (juce::var (root), true);
}

bool Session::applySerialisedState (const juce::String& json)
{
    const auto root = juce::JSON::parse (json);
    auto* object = root.getDynamicObject();
    if (object == nullptr || static_cast<int> (json::prop (object, "archiveSchema", 0)) != 1)
        return false;

    {
        const juce::ScopedLock guard (stateLock);
        const auto modelId = json::prop (object, "selectedModelId", {}).toString();
        if (ModelCatalog::find (modelId) != nullptr)
            selectedModelId = modelId;
    }
    if (auto* ensemble = json::prop (object, "ensemble", {}).getDynamicObject())
    {
        EnsembleSettings savedEnsemble;
        savedEnsemble.modelAId = json::prop (ensemble, "modelAId", {}).toString();
        savedEnsemble.modelBId = json::prop (ensemble, "modelBId", {}).toString();
        savedEnsemble.mixAmount = static_cast<float> (json::prop (ensemble, "mixAmount", 0.5));
        setEnsembleSettings (savedEnsemble);
    }
    setEnsembleSelected (static_cast<bool> (json::prop (object, "ensembleSelected", false)));
    listenOriginal.store (static_cast<bool> (json::prop (object, "listenOriginal", false)), std::memory_order_relaxed);
    if (auto* mixer = json::prop (object, "mixer", {}).getDynamicObject())
    {
        for (int i = 0; i < numCanonicalStems; ++i)
        {
            if (auto* channel = mixer->getProperty (canonicalStemId (i)).getDynamicObject())
            {
                setGain (i, static_cast<float> (json::prop (channel, "gain", 1.0)));
                setMuted (i, static_cast<bool> (json::prop (channel, "mute", false)));
                setSoloed (i, static_cast<bool> (json::prop (channel, "solo", false)));
            }
        }
    }

    // When a DAW project is reopened, reload the last completed result if its
    // job directory is still present. This is deliberately validated through
    // the same manifest loader used by a fresh separation.
    if (getRenderCache() == nullptr)
    {
        const auto savedDirectory = json::prop (object, "cacheJobDirectory", {}).toString();
        const juce::File directory (savedDirectory);
        if (savedDirectory.isNotEmpty() && juce::File::isAbsolutePath (savedDirectory) && directory.isDirectory())
        {
            juce::String restoreError;
            if (auto cache = RenderCache::loadFromJobDirectory (directory, restoreError))
            {
                publishCache (cache);
                const juce::ScopedLock guard (stateLock);
                status = {};
                status.phase = Phase::Complete;
                status.stage = "complete";
                status.progress = 1.0f;
                status.jobId = "restored-cache";
                status.modelId = cache->modelId;
                status.modelName = cache->modelName;
                status.ensemble = cache->isEnsemble;
                status.environment = cache->device;
                status.elapsedSeconds = knownElapsedSeconds (cache->elapsedSeconds);
                status.message = "Restored cached stems" + elapsedSuffix (cache->elapsedSeconds);
            }
        }
    }
    return true;
}
} // namespace stemline
