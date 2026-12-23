#include "Plugin/StemlineProcessor.h"

#include "ARA/StemlineDocumentController.h"
#include "Engine/EnsembleMixer.h"
#include "Engine/SeparationJob.h"
#include "Engine/StemFiles.h"
#include "ModelCatalog.h"
#include "Plugin/StemlinePluginEditor.h"

#include <algorithm>
#include <cmath>

namespace stemline
{
namespace
{
    /** The cached WAV to export or link for one stem.

        A real cache records the exact file it was loaded from in
        stem.sourceFile. Ensemble re-blends publish uniquely versioned stem
        files, so that recorded path must win over the legacy
        <jobDir>/stems/<id>.wav guess: after a re-blend the legacy file may
        still exist with audio from an older blend. Synthetic caches (and old
        caches that never recorded a source path) leave sourceFile empty and
        keep the legacy fallback. A recorded sourceFile that has since gone
        missing is reported as missing rather than silently replaced by a
        possibly stale legacy file.
    */
    juce::File cachedStemSourceFile (const RenderCache& cache, const StemBuffer& stem)
    {
        if (stem.sourceFile != juce::File())
            return stem.sourceFile;
        return juce::File (cache.jobDir).getChildFile ("stems").getChildFile (stem.id + ".wav");
    }
}

StemlineAudioProcessor::StemlineAudioProcessor()
    : juce::AudioProcessor (getBusesProperties()),
      fallbackSession (std::make_shared<Session>())
{
    fallbackSession->initialise();
}

StemlineAudioProcessor::~StemlineAudioProcessor()
{
    // Stops and joins the offline thread before the processor disappears. The
    // job destructor also kills a running worker process.
    activeJob.reset();
}

juce::AudioProcessor::BusesProperties StemlineAudioProcessor::getBusesProperties()
{
    return BusesProperties()
        .withInput ("Input", juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true);
}

void StemlineAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    prepareToPlayForARA (sampleRate, samplesPerBlock, getMainBusNumOutputChannels(), getProcessingPrecision());
}

void StemlineAudioProcessor::releaseResources()
{
    releaseResourcesForARA();
}

bool StemlineAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto output = layouts.getMainOutputChannelSet();
    return output == juce::AudioChannelSet::mono() || output == juce::AudioChannelSet::stereo();
}

void StemlineAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages)
{
    juce::ScopedNoDenormals noDenormals;
    auto* playHead = getPlayHead();
    if (! processBlockForARA (buffer, isRealtime(), playHead))
        processBlockBypassed (buffer, midiMessages);
}

juce::AudioProcessorEditor* StemlineAudioProcessor::createEditor()
{
    return new StemlineAudioProcessorEditor (*this);
}

const juce::String StemlineAudioProcessor::getName() const
{
    return JucePlugin_Name;
}

double StemlineAudioProcessor::getTailLengthSeconds() const
{
    double tail = 0.0;
    if (getTailLengthSecondsForARA (tail))
        return tail;
    return 0.0;
}

void StemlineAudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    const auto state = getSession()->serialiseState().toUTF8();
    destData.replaceAll (state.getAddress(), state.sizeInBytes() - 1);
}

void StemlineAudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    if (data != nullptr && sizeInBytes > 0)
        getSession()->applySerialisedState (juce::String::fromUTF8 (static_cast<const char*> (data), sizeInBytes));
}

StemlineDocumentController* StemlineAudioProcessor::getAraController() const noexcept
{
    if (auto* dc = getDocumentController())
        return dynamic_cast<StemlineDocumentController*> (
            juce::ARADocumentControllerSpecialisation::getSpecialisedDocumentController (dc));
    return nullptr;
}

StemlinePlaybackRenderer* StemlineAudioProcessor::getBoundPlaybackRenderer() const noexcept
{
    if (auto* renderer = getPlaybackRenderer<StemlinePlaybackRenderer>())
        return renderer;
    if (auto* controller = getAraController())
        if (auto* editor = getEditorRenderer())
            return controller->findPlaybackRendererForEditor (editor);
    return nullptr;
}

std::shared_ptr<Session> StemlineAudioProcessor::getSession() const
{
    // Each inserted plug-in instance owns a distinct playback renderer and
    // Session. REAPER may split editor and playback roles across separate
    // plug-in instances; getBoundPlaybackRenderer pairs them to the same
    // insert. Never fall back to another track's renderer.
    auto* renderer = getBoundPlaybackRenderer();
    if (renderer != nullptr)
        if (auto rendererSession = renderer->getSession())
            return rendererSession;
    return fallbackSession;
}

void StemlineAudioProcessor::startSeparation()
{
    if (activeJob != nullptr && activeJob->isThreadRunning())
        return;

    auto session = getSession();
    if (session->getClipInfo().timeStretched)
    {
        session->failImmediately ("Time-stretched clip is unsupported",
                                  "Set the item playrate to 1.0 (un-stretch it), then separate or export. Cached stems and Original cannot follow a host time-stretch.");
        return;
    }
    auto* controller = getAraController();
    if (controller == nullptr)
    {
        session->failImmediately ("ARA mode is not active",
                                  "Hosts load Stemline as an ARA plug-in. Use the ARA entry when inserting it in REAPER, and make sure the AU or VST3 ARA build is installed.");
        return;
    }
    auto* renderer = getBoundPlaybackRenderer();
    if (renderer == nullptr)
    {
        session->failImmediately ("The ARA renderer is not ready",
                                  "The ARA host has not assigned Stemline a playback renderer yet. Close and reopen the plug-in window or reload the project.");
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
        if (! session->isModelInstalled (modelA->id, &problem))
        {
            session->failImmediately ("Model not installed", problem);
            return;
        }
        if (! session->isModelInstalled (modelB->id, &problem))
        {
            session->failImmediately ("Model not installed", problem);
            return;
        }

        auto ensembleReader = renderer->createSourceReaderForJob (problem);
        if (ensembleReader == nullptr)
        {
            session->failImmediately ("Cannot read the ARA clip", problem);
            return;
        }
        auto ensembleClip = session->getClipInfo();
        const auto jobId = juce::Uuid().toString();
        session->beginJob (jobId, ensembleModelId, ensembleDisplayName (modelA->name, modelB->name), true);
        activeJob = std::make_unique<SeparationJob> (session, std::move (ensembleReader), std::move (ensembleClip), jobId, ensemble);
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

    // ARAAudioSourceReader is created on the message thread. The job reads and
    // destroys it on its own thread, exactly like an asynchronous buffered read.
    auto reader = renderer->createSourceReaderForJob (problem);
    if (reader == nullptr)
    {
        session->failImmediately ("Cannot read the ARA clip", problem);
        return;
    }
    auto clip = session->getClipInfo();
    const auto jobId = juce::Uuid().toString();
    session->beginJob (jobId, model->id, model->name);
    activeJob = std::make_unique<SeparationJob> (session, std::move (reader), std::move (clip), jobId);
    activeJob->launch();
}

bool StemlineAudioProcessor::startEnsembleReblend()
{
    if (activeJob != nullptr && activeJob->isThreadRunning())
        return false;

    auto session = getSession();
    if (session == nullptr || ! session->isEnsembleSelected() || session->getClipInfo().timeStretched)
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

void StemlineAudioProcessor::cancelSeparation()
{
    if (activeJob != nullptr && activeJob->isThreadRunning())
    {
        // A rejected cancel means the job already crossed its atomic commit
        // point; never overwrite "Finalizing..." with a false discard promise.
        if (activeJob->cancel())
        {
            const auto session = getSession();
            const auto status = session->getStatus();
            session->reportJobProgress (status.jobId, status.stage, status.progress, "Stopping worker and discarding partial stems...");
        }
    }
}

bool StemlineAudioProcessor::isJobRunning() const noexcept
{
    return activeJob != nullptr && activeJob->isThreadRunning();
}

bool StemlineAudioProcessor::requestSeekToClipFraction (float requestedFraction, float& appliedFraction, bool sendToHost, bool resumePlayback)
{
    if (auto* renderer = getBoundPlaybackRenderer())
        return renderer->seekToClipFraction (requestedFraction, appliedFraction, sendToHost, resumePlayback);
    return false;
}

StemlineAudioProcessor::PolledTransportCursor StemlineAudioProcessor::pollTransportCursor() const noexcept
{
    PolledTransportCursor result;
    auto* playHead = getPlayHead();
    if (playHead == nullptr)
        return result;
    const auto position = playHead->getPosition();
    if (! position.hasValue())
        return result;
    const auto time = position->getTimeInSamples();
    if (! time.hasValue())
        return result;
    auto* renderer = getBoundPlaybackRenderer();
    if (renderer == nullptr)
        return result;
    result.available = true;
    result.playing = position->getIsPlaying();
    result.clipFraction = renderer->cursorFractionForHostTimeline (*time);
    result.valid = result.clipFraction >= 0.0f;
    return result;
}

bool StemlineAudioProcessor::exportStemsTo (const juce::File& destinationDirectory, juce::String& error) const
{
    const auto session = getSession();
    if (session->getClipInfo().timeStretched)
    {
        error = "Time-stretched clips are unsupported. Set the item playrate to 1.0 before exporting.";
        return false;
    }
    const auto cache = session->getRenderCache();
    if (cache == nullptr)
    {
        error = "There are no separated stems to export yet.";
        return false;
    }
    if (! destinationDirectory.isDirectory() || ! destinationDirectory.createDirectory())
    {
        error = "Could not open the export folder " + destinationDirectory.getFullPathName();
        return false;
    }
    const auto clipName = session->getClipInfo().name;

    for (const auto& stem : cache->stems)
    {
        const auto source = cachedStemSourceFile (*cache, stem);
        if (! source.existsAsFile())
        {
            error = "A cached stem is missing: " + source.getFullPathName();
            return false;
        }
        const auto target = destinationDirectory.getChildFile (stemfiles::stemWavFileName (clipName, stem.label));
        if (target.existsAsFile() && target == source)
            continue;
        if (target.existsAsFile() && ! target.deleteFile())
        {
            error = "Could not replace existing export " + target.getFullPathName();
            return false;
        }
        if (! source.copyFileTo (target))
        {
            error = "Could not copy " + source.getFileName() + " to " + destinationDirectory.getFullPathName();
            return false;
        }
    }
    return true;
}

bool StemlineAudioProcessor::exportMixdownsTo (const juce::File& destinationDirectory,
                                               const std::vector<mixdown::Recipe>& recipes,
                                               bool includeIndividualStems,
                                               std::vector<mixdown::RenderedMixdown>& renderedMixdownsOut,
                                               int& stemsExported,
                                               juce::String& error)
{
    renderedMixdownsOut.clear();
    stemsExported = 0;
    const auto session = getSession();
    if (session->getClipInfo().timeStretched)
    {
        error = "Time-stretched clips are unsupported. Set the item playrate to 1.0 before exporting.";
        return false;
    }
    if (isJobRunning())
    {
        error = "Wait for the current render to finish before exporting mixes.";
        return false;
    }

    // The job check comes first so the cache and its generation below are
    // read from the same settled result: a finished job publishes its cache
    // before its thread stops running, and a new job cannot start while this
    // synchronous message-thread export runs. Records are tagged with the
    // generation of the cache they were actually rendered from.
    const auto cache = session->getRenderCache();
    if (cache == nullptr)
    {
        error = "There are no separated stems to export yet.";
        return false;
    }

    // Records are tagged with the generation current before pruning. Should a
    // publish ever race this export, the tag can only be stale, and store()
    // then refuses to promote these rows into the newer generation's library.
    const auto generation = session->getCacheGeneration();

    // Prune superseded or invalid READY records before exporting. A stale row
    // must not survive alongside (or be merged into) the fresh library.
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
        return false; // no partial promotion: the library keeps its valid records only

    // Promote the whole batch only after every mix and stem was exported.
    // Records replace any stored record with the same recipe id.
    renderedMixdownLibrary.store (generation, fresh);
    renderedMixdownsOut = std::move (fresh);
    error.clear();
    return true;
}

std::vector<mixdown::RenderedMixdown> StemlineAudioProcessor::getRenderedMixdowns (juce::String* notice)
{
    const auto session = getSession();
    // mixdown::RenderedMixdownLibrary owns generation tracking, drop-link
    // repair, individual pruning and the user-facing notice.
    return renderedMixdownLibrary.get (session->getCacheGeneration(),
                                       session->getClipInfo().name,
                                       notice);
}

void StemlineAudioProcessor::removeRenderedMixdown (const juce::String& recipeId)
{
    const auto session = getSession();
    // Deletes only that record's cached and drop files, even when one of them
    // is already missing, and leaves every other READY row untouched.
    renderedMixdownLibrary.remove (session->getCacheGeneration(),
                                   session->getClipInfo().name,
                                   recipeId);
}

juce::File StemlineAudioProcessor::getStemDropFile (const juce::String& stemId, juce::String& error) const
{
    const auto session = getSession();
    if (session->getClipInfo().timeStretched)
    {
        error = "Time-stretched clips are unsupported. Set the item playrate to 1.0 before dragging stems.";
        return juce::File();
    }
    if (isJobRunning())
    {
        error = "Wait for the current render to finish before dragging a stem.";
        return juce::File();
    }
    // Read the cache after the job check so a finished re-blend's freshly
    // published versioned stem files are what gets linked into the drop folder.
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

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new stemline::StemlineAudioProcessor();
}
