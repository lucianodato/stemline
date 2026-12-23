#include "Desktop/StandaloneBackend.h"

#include "Engine/EnsembleMixer.h"
#include "Engine/SeparationJob.h"
#include "Engine/StemFiles.h"
#include "Engine/WaveformData.h"
#include "ModelCatalog.h"

#include <algorithm>
#include <cmath>

namespace stemline
{
namespace
{
    juce::File cachedStemSourceFile (const RenderCache& cache, const StemBuffer& stem)
    {
        if (stem.sourceFile != juce::File())
            return stem.sourceFile;
        return juce::File (cache.jobDir).getChildFile ("stems").getChildFile (stem.id + ".wav");
    }

    constexpr const char* supportedAudioExtensions[] = { ".wav", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".ogg" };

    std::unique_ptr<juce::AudioFormatReader> createReader (juce::AudioFormatManager& formats, const juce::File& file)
    {
        if (! file.existsAsFile())
            return {};
        return std::unique_ptr<juce::AudioFormatReader> (formats.createReaderFor (file));
    }
}

StandaloneBackend::StandaloneBackend()
    : session (std::make_shared<Session>())
{
    formatManager.registerBasicFormats();
    session->initialise();
    preparePlaybackDevice();
}

StandaloneBackend::~StandaloneBackend()
{
    stopPlayback();
    activeJob.reset();
    deviceManager.removeAudioCallback (this);
    deviceManager.closeAudioDevice();
}

void StandaloneBackend::preparePlaybackDevice()
{
    const auto error = deviceManager.initialiseWithDefaultDevices (0, 2);
    if (error.isNotEmpty())
        return;
    if (auto* device = deviceManager.getCurrentAudioDevice())
    {
        if (device->getCurrentSampleRate() > 0.0)
            renderSampleRate = device->getCurrentSampleRate();
    }
    deviceManager.addAudioCallback (this);
}

bool StandaloneBackend::isAraBound() const
{
    return hasAudio();
}

bool StandaloneBackend::hasAudio() const noexcept
{
    const juce::ScopedLock guard (documentLock);
    return sourceDocument != nullptr;
}

juce::String StandaloneBackend::getLoadedFileName() const
{
    const juce::ScopedLock guard (documentLock);
    return sourceFile.getFileName();
}

bool StandaloneBackend::isSupportedAudioFile (const juce::File& file)
{
    if (! file.existsAsFile() || file.isDirectory())
        return false;
    const auto extension = file.getFileExtension().toLowerCase();
    for (const auto* supported : supportedAudioExtensions)
        if (extension == supported)
            return true;
    return false;
}

bool StandaloneBackend::openAudioFile (const juce::File& file, juce::String& error)
{
    stopPlayback();
    activeJob.reset();

    auto reader = createReader (formatManager, file);
    if (reader == nullptr)
    {
        error = "Could not open " + file.getFileName() + ". Choose a WAV, AIFF, FLAC or MP3 audio file.";
        return false;
    }
    if (reader->lengthInSamples <= 0)
    {
        error = file.getFileName() + " contains no audio.";
        return false;
    }
    if (reader->numChannels < 1 || reader->numChannels > 2)
    {
        error = "Stemline accepts mono or stereo audio files.";
        return false;
    }
    if (reader->lengthInSamples > std::numeric_limits<int>::max())
    {
        error = "That file is too long for the current prototype.";
        return false;
    }

    const auto sourceRate = reader->sampleRate > 0.0 ? reader->sampleRate : renderSampleRate;
    const auto sourceFrames = reader->lengthInSamples;
    const auto sourceChannels = static_cast<int> (reader->numChannels);

    auto document = std::make_shared<SourceDocument>();
    document->originalSampleRate = sourceRate;
    document->originalFrameCount = sourceFrames;
    juce::AudioBuffer<float> original (sourceChannels, static_cast<int> (sourceFrames));
    original.clear();
    if (! reader->read (&original, 0, original.getNumSamples(), 0, true, true))
    {
        error = "Could not read samples from " + file.getFileName() + ".";
        return false;
    }

    const auto targetRate = renderSampleRate > 0.0 ? renderSampleRate : sourceRate;
    const auto targetFrames = juce::jmax<juce::int64> (1, static_cast<juce::int64> (
        std::llround (static_cast<double> (sourceFrames) * targetRate / sourceRate)));
    if (std::abs (targetRate - sourceRate) < 0.01)
    {
        document->audio = std::move (original);
    }
    else if (targetFrames <= std::numeric_limits<int>::max())
    {
        document->audio.setSize (sourceChannels, static_cast<int> (targetFrames));
        document->audio.clear();
        const auto speedRatio = sourceRate / targetRate;
        for (int channel = 0; channel < sourceChannels; ++channel)
        {
            juce::LagrangeInterpolator interpolator;
            interpolator.reset();
            interpolator.process (speedRatio,
                                  original.getReadPointer (channel),
                                  document->audio.getWritePointer (channel),
                                  static_cast<int> (targetFrames));
        }
    }
    else
    {
        error = "That file is too long for the current renderer.";
        return false;
    }

    session->clearResult();
    ClipInfo info;
    info.valid = true;
    info.sourceCount = 1;
    info.name = file.getFileName();
    info.sampleRate = sourceRate;
    info.numChannels = sourceChannels;
    info.frameCount = sourceFrames;
    info.durationSeconds = static_cast<double> (sourceFrames) / sourceRate;
    info.renderSampleRate = targetRate;
    info.timeStretched = false;
    session->setClipInfo (info);

    if (auto overview = WaveformOverview::fromSourceReader (*reader))
    {
        const auto token = ++sourceWaveformToken;
        session->beginSourceWaveformPreview (token);
        session->acceptSourceWaveformPreview (token, overview);
    }

    {
        const juce::ScopedLock guard (documentLock);
        sourceFile = file;
        sourceDocument = std::move (document);
    }
    positionSamples.store (0, std::memory_order_release);
    playing.store (false, std::memory_order_release);
    session->reportPlaybackCursor (0.0f, false);
    error.clear();
    return true;
}

void StandaloneBackend::startSeparation()
{
    if (activeJob != nullptr && activeJob->isThreadRunning())
        return;

    auto clip = session->getClipInfo();
    if (! clip.valid)
    {
        session->failImmediately ("No audio file loaded",
                                  "Open an audio file or drop one on this window, then separate it.");
        return;
    }

    auto reader = createReader (formatManager, sourceFile);
    if (reader == nullptr)
    {
        session->failImmediately ("Cannot read the audio file",
                                  "The loaded file is missing or unreadable: " + sourceFile.getFullPathName());
        return;
    }

    if (session->isEnsembleSelected())
    {
        const auto ensemble = session->getEnsembleSettings();
        if (! Session::isValidEnsembleSettings (ensemble))
        {
            session->failImmediately ("Ensemble models are unavailable",
                                      "Choose two complete four-stem models in the 4-stem group's Ensemble tab.");
            return;
        }
        const auto* modelA = ModelCatalog::find (ensemble.modelAId);
        const auto* modelB = ModelCatalog::find (ensemble.modelBId);
        if (modelA == nullptr || modelB == nullptr)
        {
            session->failImmediately ("Ensemble models are unavailable", "One of the selected models is no longer in the catalog.");
            return;
        }
        juce::String problem;
        if (! session->isModelInstalled (modelA->id, &problem) || ! session->isModelInstalled (modelB->id, &problem))
        {
            session->failImmediately ("Model not installed", problem);
            return;
        }

        const auto jobId = juce::Uuid().toString();
        session->beginJob (jobId, ensembleModelId, ensembleDisplayName (modelA->name, modelB->name), true);
        activeJob = std::make_unique<SeparationJob> (session, std::move (reader), std::move (clip), jobId, ensemble);
        activeJob->launch();
        return;
    }

    const auto modelId = session->getSelectedModelId();
    const auto* model = ModelCatalog::find (modelId);
    if (model == nullptr)
    {
        session->failImmediately ("No model selected", "Open the Model Library and choose a model.");
        return;
    }
    juce::String problem;
    if (! session->isModelInstalled (modelId, &problem))
    {
        session->failImmediately ("Model not installed", problem);
        return;
    }

    const auto jobId = juce::Uuid().toString();
    session->beginJob (jobId, model->id, model->name);
    activeJob = std::make_unique<SeparationJob> (session, std::move (reader), std::move (clip), jobId);
    activeJob->launch();
}

bool StandaloneBackend::startEnsembleReblend()
{
    if (activeJob != nullptr && activeJob->isThreadRunning())
        return false;

    if (session == nullptr || ! session->isEnsembleSelected())
        return false;
    const auto cache = session->getRenderCache();
    if (cache == nullptr || ! cache->isEnsemble || ! cache->hasUsableEnsembleParts())
        return false;
    const auto settings = session->getEnsembleSettings();
    if (! Session::isValidEnsembleSettings (settings))
        return false;
    if (cache->ensembleModelAId != settings.modelAId || cache->ensembleModelBId != settings.modelBId)
        return false;
    const auto targetMix = clampEnsembleMix (settings.mixAmount);
    if (std::abs (cache->ensembleMix - targetMix) < 0.0005f)
        return false;
    const auto* modelA = ModelCatalog::find (settings.modelAId);
    const auto* modelB = ModelCatalog::find (settings.modelBId);
    if (modelA == nullptr || modelB == nullptr)
        return false;

    const auto jobId = juce::Uuid().toString();
    session->beginJob (jobId, ensembleModelId, ensembleDisplayName (modelA->name, modelB->name), true);
    activeJob = std::make_unique<SeparationJob> (session, cache, targetMix, jobId);
    activeJob->launch();
    return true;
}

void StandaloneBackend::cancelSeparation()
{
    if (activeJob != nullptr && activeJob->isThreadRunning())
    {
        if (activeJob->cancel())
        {
            const auto status = session->getStatus();
            session->reportJobProgress (status.jobId, status.stage, status.progress,
                                        "Stopping worker and discarding partial stems...");
        }
    }
}

bool StandaloneBackend::isJobRunning() const
{
    return activeJob != nullptr && activeJob->isThreadRunning();
}

bool StandaloneBackend::requestOpenAudioFile()
{
    if (openFileHandler == nullptr)
        return false;
    openFileHandler();
    return true;
}

bool StandaloneBackend::requestSeekToClipFraction (float requestedFraction,
                                                   float& appliedFraction,
                                                   bool,
                                                   bool resumePlayback)
{
    std::shared_ptr<const SourceDocument> document;
    {
        const juce::ScopedLock guard (documentLock);
        document = sourceDocument;
    }
    if (document == nullptr || ! std::isfinite (requestedFraction))
        return false;
    const auto frames = juce::jmax (1, document->audio.getNumSamples());
    const auto fraction = juce::jlimit (0.0f, 1.0f, requestedFraction);
    appliedFraction = fraction;
    const auto newPosition = static_cast<juce::int64> (std::llround (static_cast<double> (fraction) * static_cast<double> (frames - 1)));
    positionSamples.store (juce::jlimit<juce::int64> (0, frames - 1, newPosition), std::memory_order_release);
    if (resumePlayback)
        playing.store (true, std::memory_order_release);
    session->reportPlaybackCursor (fraction, playing.load (std::memory_order_relaxed));
    return true;
}

StandaloneBackend::PolledTransportCursor StandaloneBackend::pollTransportCursor() const
{
    PolledTransportCursor result;
    std::shared_ptr<const SourceDocument> document;
    {
        const juce::ScopedLock guard (documentLock);
        document = sourceDocument;
    }
    if (document == nullptr || document->audio.getNumSamples() <= 0)
        return result;
    const auto total = static_cast<juce::int64> (document->audio.getNumSamples());
    const auto position = juce::jlimit<juce::int64> (0, total, positionSamples.load (std::memory_order_acquire));
    result.available = true;
    result.valid = true;
    result.playing = playing.load (std::memory_order_relaxed);
    result.clipFraction = static_cast<float> (static_cast<double> (position) / static_cast<double> (total));
    return result;
}

void StandaloneBackend::togglePlayback()
{
    if (! hasAudio())
        return;
    const auto total = pollTransportCursor();
    if (total.clipFraction >= 0.9999f)
        positionSamples.store (0, std::memory_order_release);
    const bool next = ! playing.load (std::memory_order_relaxed);
    playing.store (next, std::memory_order_release);
    session->reportPlaybackCursor (pollTransportCursor().clipFraction, next);
}

void StandaloneBackend::stopPlayback()
{
    playing.store (false, std::memory_order_release);
    positionSamples.store (0, std::memory_order_release);
    session->reportPlaybackCursor (0.0f, false);
}

double StandaloneBackend::getDurationSeconds() const noexcept
{
    const auto info = session->getClipInfo();
    return info.valid ? info.durationSeconds : 0.0;
}

double StandaloneBackend::getPositionSeconds() const noexcept
{
    const auto total = getDurationSeconds();
    if (total <= 0.0)
        return 0.0;
    const auto cursor = pollTransportCursor();
    return cursor.valid ? total * static_cast<double> (cursor.clipFraction) : 0.0;
}

void StandaloneBackend::audioDeviceAboutToStart (juce::AudioIODevice* device)
{
    if (device != nullptr && device->getCurrentSampleRate() > 0.0)
        renderSampleRate = device->getCurrentSampleRate();
}

void StandaloneBackend::audioDeviceStopped() {}

void StandaloneBackend::audioDeviceIOCallbackWithContext (const float* const*, int,
                                                          float* const* outputChannelData,
                                                          int numOutputChannels,
                                                          int numSamples,
                                                          const juce::AudioIODeviceCallbackContext&)
{
    for (int channel = 0; channel < numOutputChannels; ++channel)
        if (outputChannelData[channel] != nullptr)
            juce::FloatVectorOperations::clear (outputChannelData[channel], numSamples);

    if (numOutputChannels <= 0 || numSamples <= 0)
        return;

    std::shared_ptr<const SourceDocument> document;
    {
        const juce::ScopedLock guard (documentLock);
        document = sourceDocument;
    }
    if (document == nullptr || ! playing.load (std::memory_order_acquire))
        return;

    const auto total = document->audio.getNumSamples();
    auto position = positionSamples.load (std::memory_order_acquire);
    if (position >= total)
    {
        position = 0;
        playing.store (false, std::memory_order_release);
        positionSamples.store (0, std::memory_order_release);
        session->reportPlaybackCursor (1.0f, false);
        return;
    }

    // shortcut: the cache pointer is read through Session's short lock; move to
    // a retained atomic pointer if real-time playback ever glitches under load.
    const auto cacheHolder = session->getRenderCache();
    const auto* cache = cacheHolder.get();
    const bool playOriginal = session->isListeningToOriginal() || cache == nullptr;
    const auto remaining = static_cast<int> (juce::jmin<juce::int64> (numSamples, total - position));

    if (playOriginal)
    {
        const auto sourceChannels = document->audio.getNumChannels();
        for (int channel = 0; channel < numOutputChannels; ++channel)
            if (outputChannelData[channel] != nullptr && sourceChannels > 0)
                juce::FloatVectorOperations::copy (outputChannelData[channel],
                                                   document->audio.getReadPointer (channel % sourceChannels)
                                                       + static_cast<int> (position),
                                                   remaining);
    }
    else
    {
        const bool anySolo = session->hasAnySolo (*cache);
        for (const auto& stem : cache->stems)
        {
            if (session->isMuted (stem.mixIndex))
                continue;
            if (anySolo && ! session->isSoloed (stem.mixIndex))
                continue;
            const auto gain = session->getGain (stem.mixIndex);
            if (gain <= 0.0f || stem.audio.getNumSamples() <= position)
                continue;
            const auto count = juce::jmin (remaining, stem.audio.getNumSamples() - static_cast<int> (position));
            for (int channel = 0; channel < numOutputChannels; ++channel)
                if (outputChannelData[channel] != nullptr && stem.audio.getNumChannels() > 0)
                    juce::FloatVectorOperations::addWithMultiply (
                        outputChannelData[channel],
                        stem.audio.getReadPointer (channel % stem.audio.getNumChannels()) + static_cast<int> (position),
                        gain, count);
        }
    }

    position += remaining;
    if (position >= total)
    {
        positionSamples.store (0, std::memory_order_release);
        playing.store (false, std::memory_order_release);
        session->reportPlaybackCursor (1.0f, false);
    }
    else
    {
        positionSamples.store (position, std::memory_order_release);
        session->reportPlaybackCursor (static_cast<float> (static_cast<double> (position) / static_cast<double> (total)),
                                       playing.load (std::memory_order_relaxed));
    }
}

bool StandaloneBackend::exportMixdownsTo (const juce::File& destinationDirectory,
                                          const std::vector<mixdown::Recipe>& recipes,
                                          bool includeIndividualStems,
                                          std::vector<mixdown::RenderedMixdown>& renderedMixdownsOut,
                                          int& stemsExported,
                                          juce::String& error)
{
    renderedMixdownsOut.clear();
    stemsExported = 0;
    if (isJobRunning())
    {
        error = "Wait for the current render to finish before exporting mixes.";
        return false;
    }
    const auto cache = session->getRenderCache();
    if (cache == nullptr)
    {
        error = "There are no separated stems to export yet.";
        return false;
    }
    const auto generation = session->getCacheGeneration();
    getRenderedMixdowns();

    std::vector<mixdown::RenderedMixdown> fresh;
    if (! mixdown::exportMixdownsTo (*cache,
                                     destinationDirectory,
                                     session->getClipInfo().name,
                                     recipes,
                                     includeIndividualStems,
                                     fresh,
                                     stemsExported,
                                     error))
        return false;

    renderedMixdownLibrary.store (generation, fresh);
    renderedMixdownsOut = std::move (fresh);
    error.clear();
    return true;
}

std::vector<mixdown::RenderedMixdown> StandaloneBackend::getRenderedMixdowns (juce::String* notice)
{
    return renderedMixdownLibrary.get (session->getCacheGeneration(),
                                       session->getClipInfo().name,
                                       notice);
}

void StandaloneBackend::removeRenderedMixdown (const juce::String& recipeId)
{
    renderedMixdownLibrary.remove (session->getCacheGeneration(),
                                   session->getClipInfo().name,
                                   recipeId);
}

juce::File StandaloneBackend::getStemDropFile (const juce::String& stemId, juce::String& error) const
{
    if (isJobRunning())
    {
        error = "Wait for the current render to finish before dragging a stem.";
        return juce::File();
    }
    const auto cache = session->getRenderCache();
    if (cache == nullptr)
    {
        error = "There are no separated stems to drag yet.";
        return juce::File();
    }
    const auto* stem = cache->findStem (stemId.toLowerCase());
    if (stem == nullptr)
    {
        error = "That stem is not part of the current result.";
        return juce::File();
    }
    const auto label = stem->label.isNotEmpty() ? stem->label : displayStemName (stem->id);
    const auto source = cachedStemSourceFile (*cache, *stem);
    juce::File dropFile;
    if (! stemfiles::prepareStemDropFile (source,
                                          juce::File (cache->jobDir).getChildFile ("drop"),
                                          session->getClipInfo().name,
                                          label,
                                          dropFile,
                                          error))
        return juce::File();
    return dropFile;
}
} // namespace stemline
