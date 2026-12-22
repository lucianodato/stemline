#include "Engine/SeparationJob.h"
#include "Engine/EnsembleMixer.h"
#include "JsonUtils.h"

#include "AppPaths.h"
#include "ModelCatalog.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace stemline
{
namespace
{
    constexpr const char* eventPrefix = "STEMLINE_EVENT ";
    constexpr double maxDurationSeconds = 3.0 * 60.0 * 60.0;

    juce::String shellQuote (const juce::String& value)
    {
        return "'" + value.replace ("'", "'\\''") + "'";
    }

    juce::String formatBlendTime (double seconds)
    {
        if (seconds < 0.1)
            return juce::String (juce::roundToInt (seconds * 1000.0)) + " ms";
        return juce::String (seconds, 2) + "s";
    }

    bool isNativeArchitecture (const juce::String& architecture)
    {
        return architecture == "bs_roformer" || architecture == "scnet"
            || architecture == "htdemucs" || architecture == "mdx23c"
            || architecture == "mel_band_roformer";
    }

    juce::File nativeHelperFor (const juce::String& architecture)
    {
        if (architecture == "mdx23c")
            return paths::nativeHelper().getSiblingFile ("stemline-mlx-mdx23c");
        if (architecture == "mel_band_roformer")
            return paths::nativeHelper().getSiblingFile ("stemline-mlx-melband");
        if (architecture == "scnet" || architecture == "htdemucs")
            return paths::nativeHelper().getSiblingFile ("stemline-mlx-scnet");
        return paths::nativeHelper();
    }

    juce::String nativeJobFlag (const juce::String& architecture)
    {
        if (architecture == "mdx23c") return " --mdx-job ";
        if (architecture == "mel_band_roformer") return " --mb-job ";
        if (architecture == "scnet") return " --scnet-job ";
        if (architecture == "htdemucs") return " --ht-job ";
        return " --bs-job ";
    }

    bool nativeJobNeedsModelId (const juce::String& architecture)
    {
        return architecture == "bs_roformer" || architecture == "mdx23c"
            || architecture == "mel_band_roformer";
    }

    struct DrainedLog
    {
        std::unique_ptr<juce::FileInputStream> stream;
        juce::int64 position = 0;
        juce::String partial;
        std::vector<juce::String> lines;
    };

    void drainLog (DrainedLog& state, const juce::File& file)
    {
        state.lines.clear();
        if (! file.existsAsFile())
            return;
        if (state.stream == nullptr)
        {
            state.stream = std::make_unique<juce::FileInputStream> (file);
            if (! state.stream->openedOk())
            {
                state.stream.reset();
                return;
            }
        }
        if (file.getSize() < state.position)
            state.position = 0;
        state.stream->setPosition (state.position);
        std::array<char, 8192> buffer {};
        for (;;)
        {
            const auto count = state.stream->read (buffer.data(), static_cast<int> (buffer.size()));
            if (count <= 0)
                break;
            state.position += count;
            state.partial += juce::String::fromUTF8 (buffer.data(), count);
        }
        for (;;)
        {
            const auto newline = state.partial.indexOfChar ('\n');
            if (newline < 0)
                break;
            auto line = state.partial.substring (0, newline).trimEnd();
            state.partial = state.partial.substring (newline + 1);
            state.lines.push_back (std::move (line));
        }
        if (state.partial.length() > 1024 * 1024)
            state.partial = state.partial.substring (state.partial.length() - 65536);
    }
}

SeparationJob::SeparationJob (std::shared_ptr<Session> sessionIn,
                              std::unique_ptr<juce::AudioFormatReader> sourceReaderIn,
                              ClipInfo clipInfo,
                              juce::String jobIdIn)
    : juce::Thread ("Stemline offline separation"),
      session (std::move (sessionIn)),
      sourceReader (std::move (sourceReaderIn)),
      clip (std::move (clipInfo)),
      jobId (std::move (jobIdIn)),
      jobDir (paths::jobsDir().getChildFile (jobId))
{
}

SeparationJob::SeparationJob (std::shared_ptr<Session> sessionIn,
                              std::unique_ptr<juce::AudioFormatReader> sourceReaderIn,
                              ClipInfo clipInfo,
                              juce::String jobIdIn,
                              EnsembleSettings ensemblePlanIn)
    : juce::Thread ("Stemline offline ensemble"),
      session (std::move (sessionIn)),
      sourceReader (std::move (sourceReaderIn)),
      clip (std::move (clipInfo)),
      jobId (std::move (jobIdIn)),
      jobDir (paths::jobsDir().getChildFile (jobId)),
      ensembleMode (true),
      ensemblePlan (std::move (ensemblePlanIn))
{
}

SeparationJob::SeparationJob (std::shared_ptr<Session> sessionIn,
                              std::shared_ptr<const RenderCache> reblendBaseIn,
                              float reblendMixIn,
                              juce::String jobIdIn)
    : juce::Thread ("Stemline ensemble re-blend"),
      session (std::move (sessionIn)),
      jobId (std::move (jobIdIn)),
      jobDir (reblendBaseIn != nullptr ? juce::File (reblendBaseIn->jobDir) : juce::File()),
      reblendBase (std::move (reblendBaseIn)),
      reblendMix (reblendMixIn)
{
}

SeparationJob::~SeparationJob()
{
    // Cooperative shutdown: cancel() either accepts a still-cancellable job or
    // refuses because its atomic commit point has passed. All blocking I/O in
    // the worker is abort-aware, so the join is prompt and never force-kills a
    // thread whose member buffers are still in use.
    cancel();
    if (isThreadRunning())
        stopThread (-1);
}

void SeparationJob::launch()
{
    startThread (juce::Thread::Priority::normal);
}

bool SeparationJob::cancel()
{
    auto expected = ControlState::Running;
    return controlState.compare_exchange_strong (expected, ControlState::Cancelled, std::memory_order_acq_rel);
}

bool SeparationJob::isCancellationRequested() const noexcept
{
    return controlState.load (std::memory_order_acquire) == ControlState::Cancelled;
}

bool SeparationJob::beginCommit()
{
    auto expected = ControlState::Running;
    if (! controlState.compare_exchange_strong (expected, ControlState::Committing, std::memory_order_acq_rel))
        return false;
    session->markJobCommitting (jobId);
    return true;
}

void SeparationJob::forceKillChild()
{
    if (child.isRunning())
        child.kill();
}

void SeparationJob::fail (const juce::String& title, const juce::String& detail)
{
    session->failJob (jobId, title, detail);
}

void SeparationJob::run()
{
    if (reblendBase != nullptr)
    {
        runReblend();
        return;
    }

    session->reportJobProgress (jobId, "preparing", 0.02f, "Preparing clip for Metal");

    if (! paths::ensureDirectories() || ! jobDir.createDirectory())
    {
        fail ("Could not create a job folder", "Check write permissions for " + paths::dataDir().getFullPathName());
        return;
    }
    if (sourceReader == nullptr || sourceReader->lengthInSamples <= 0)
    {
        fail ("No audio to separate", "Stemline could not open samples from this ARA audio source.");
        return;
    }
    if (sourceReader->numChannels < 1 || sourceReader->numChannels > 2)
    {
        fail ("Unsupported channel layout", "The first version of Stemline accepts mono or stereo clips.");
        return;
    }
    const auto sourceSeconds = static_cast<double> (sourceReader->lengthInSamples) / sourceReader->sampleRate;
    if (sourceSeconds > maxDurationSeconds)
    {
        fail ("Clip is too long for this prototype", "The current safety limit is three hours per ARA source.");
        return;
    }

    const auto inputFile = jobDir.getChildFile ("input.wav");
    juce::String error;
    if (! exportInputToWav (inputFile, error))
    {
        if (isCancellationRequested())
        {
            jobDir.deleteRecursively();
            session->finishCancelled (jobId);
        }
        else
        {
            fail ("Could not read the ARA audio source", error);
        }
        return;
    }
    if (isCancellationRequested())
    {
        jobDir.deleteRecursively();
        session->finishCancelled (jobId);
        return;
    }

    if (ensembleMode)
    {
        runEnsemble();
        return;
    }

    if (! writeRequest (error))
    {
        fail ("Could not prepare the MLX job", error);
        return;
    }

    const auto settings = session->getSettings();
    const auto python = settings.resolvedPythonPath();
    const auto worker = settings.resolvedWorkerPath();
    const auto* nativeModel = ModelCatalog::find (session->getStatus().modelId);
    const auto nativeWeights = nativeModel != nullptr ? session->weightsFile (*nativeModel).getSiblingFile ("native.safetensors") : juce::File();
    const bool nativeArchitecture = nativeModel != nullptr && isNativeArchitecture (nativeModel->architecture);
    const auto nativeHelper = nativeModel != nullptr ? nativeHelperFor (nativeModel->architecture) : juce::File();
    const bool nativeJob = nativeArchitecture && nativeWeights.existsAsFile() && nativeHelper.existsAsFile();
    const auto stdoutFile = jobDir.getChildFile ("worker.stdout.log");
    const auto stderrFile = jobDir.getChildFile ("worker.stderr.log");
    stdoutFile.deleteFile();
    stderrFile.deleteFile();

    juce::String command;
    if (nativeJob)
    {
        const auto targetRate = static_cast<int> (std::llround (session->getClipInfo().renderSampleRate > 0.0 ? session->getClipInfo().renderSampleRate : sourceReader->sampleRate));
        const auto sourceRate = static_cast<double> (sourceReader->sampleRate);
        const auto targetFrames = juce::jmax<juce::int64> (1, static_cast<juce::int64> (std::llround (static_cast<double> (sourceReader->lengthInSamples) * static_cast<double> (targetRate) / sourceRate)));
        command = "exec " + shellQuote (nativeHelper.getFullPathName())
                + nativeJobFlag (nativeModel->architecture)
                + shellQuote (nativeWeights.getFullPathName()) + " " + shellQuote (inputFile.getFullPathName()) + " "
                + shellQuote (jobDir.getFullPathName()) + " " + juce::String (targetRate) + " " + juce::String (targetFrames)
                + " " + shellQuote (nativeModel->name)
                + (nativeJobNeedsModelId (nativeModel->architecture) ? " " + shellQuote (nativeModel->id) : juce::String())
                + " > " + shellQuote (stdoutFile.getFullPathName())
                + " 2> " + shellQuote (stderrFile.getFullPathName());
    }
    else
    {
        command = "exec " + shellQuote (python) + " " + shellQuote (worker)
                + " --request " + shellQuote (requestFile.getFullPathName())
                + " > " + shellQuote (stdoutFile.getFullPathName())
                + " 2> " + shellQuote (stderrFile.getFullPathName());
    }
    const juce::StringArray arguments { "/bin/sh", "-c", command };
    if (! child.start (arguments, 0))
    {
        fail ("Could not launch the Metal worker", "The backend could not start (" + (nativeJob ? nativeHelper.getFullPathName() : python) + "). Reinstall Stemline with scripts/install_local.sh.");
        return;
    }

    session->reportJobProgress (jobId, "starting", 0.08f, "Launching Metal worker");
    DrainedLog stdoutLog, stderrLog;
    while (child.isRunning())
    {
        if (isCancellationRequested())
            break;
        drainLog (stdoutLog, stdoutFile);
        for (const auto& line : stdoutLog.lines)
            handleEventLine (line);
        drainLog (stderrLog, stderrFile);
        stderrLog.lines.clear();
        if (threadShouldExit())
            break;
        wait (75);
    }

    // Drain anything written between the last poll and process exit.
    drainLog (stdoutLog, stdoutFile);
    for (const auto& line : stdoutLog.lines)
        handleEventLine (line);
    drainLog (stderrLog, stderrFile);
    stderrLog.lines.clear();

    if (isCancellationRequested() || threadShouldExit())
    {
        forceKillChild();
        for (int i = 0; i < 60 && child.isRunning(); ++i)
            wait (50);
        jobDir.deleteRecursively();
        sourceReader.reset();
        session->finishCancelled (jobId);
        return;
    }

    const auto exitCode = child.getExitCode();
    const auto manifestFile = jobDir.getChildFile ("manifest.json");
    if (! sawComplete || ! manifestFile.existsAsFile() || workerError.isNotEmpty())
    {
        auto title = workerError.isNotEmpty() ? workerError : "Metal separation did not complete";
        juce::String detail = workerErrorDetail;
        if (detail.isEmpty())
        {
            const auto errorFile = jobDir.getChildFile ("error.json");
            if (errorFile.existsAsFile())
            {
                const auto errorJson = juce::JSON::parse (errorFile.loadFileAsString());
                detail = json::prop (errorJson, "detail", json::prop (errorJson, "message", {})).toString();
            }
        }
        if (detail.isEmpty())
            detail = "Worker exit code: " + juce::String (static_cast<int> (exitCode));
        detail += "\n\nWorker log: " + stderrFile.getFullPathName();
        fail (title, detail);
        return;
    }

    session->reportJobProgress (jobId, "loading_results", 0.99f, "Loading stems into the ARA playback cache");
    const auto abortLoading = [this]
    {
        return isCancellationRequested() || threadShouldExit();
    };
    auto cache = RenderCache::loadFromJobDirectory (jobDir, error, abortLoading);
    if (cache == nullptr)
    {
        if (isCancellationRequested() || threadShouldExit())
        {
            jobDir.deleteRecursively();
            session->finishCancelled (jobId);
        }
        else
        {
            fail ("Could not load separated stems", error);
        }
        return;
    }
    if (isCancellationRequested() || threadShouldExit() || ! beginCommit())
    {
        // Cancel may arrive during the final decode or in the gap before the
        // atomic commit claim. The fresh job folder is discarded and the
        // previous cache stays in place.
        jobDir.deleteRecursively();
        session->finishCancelled (jobId);
        return;
    }
    session->completeJob (jobId, cache);
}

bool SeparationJob::runEnsembleModel (const ModelInfo& info,
                                     int partIndex,
                                     const juce::File& partDirectory,
                                     float progressBase,
                                     float progressSpan,
                                     int targetRate,
                                     juce::int64 targetFrames,
                                     juce::String& errorTitle,
                                     juce::String& errorDetail,
                                     bool& cancelled)
{
    cancelled = false;
    const auto nativeWeights = session->weightsFile (info).getSiblingFile ("native.safetensors");
    const auto nativeHelper = nativeHelperFor (info.architecture);
    if (! nativeHelper.existsAsFile() || ! nativeWeights.existsAsFile())
    {
        errorTitle = "Metal backend unavailable for " + info.name;
        errorDetail = "The native helper or converted weights for " + info.name
                    + " are missing. Reinstall Stemline with scripts/install_local.sh and reopen the plug-in.";
        return false;
    }

    const auto stdoutFile = partDirectory.getChildFile ("worker.stdout.log");
    const auto stderrFile = partDirectory.getChildFile ("worker.stderr.log");
    stdoutFile.deleteFile();
    stderrFile.deleteFile();
    const auto inputFile = jobDir.getChildFile ("input.wav");
    const auto command = "exec " + shellQuote (nativeHelper.getFullPathName()) + nativeJobFlag (info.architecture)
        + shellQuote (nativeWeights.getFullPathName()) + " " + shellQuote (inputFile.getFullPathName()) + " "
        + shellQuote (partDirectory.getFullPathName()) + " " + juce::String (targetRate) + " "
        + juce::String (targetFrames) + " " + shellQuote (info.name)
        + (nativeJobNeedsModelId (info.architecture) ? " " + shellQuote (info.id) : juce::String()) + " > "
        + shellQuote (stdoutFile.getFullPathName()) + " 2> " + shellQuote (stderrFile.getFullPathName());
    const juce::StringArray arguments { "/bin/sh", "-c", command };
    if (! child.start (arguments, 0))
    {
        errorTitle = "Could not launch " + info.name;
        errorDetail = "The backend could not start " + nativeHelper.getFullPathName()
                    + ". Reinstall Stemline with scripts/install_local.sh.";
        return false;
    }

    // partIndex 0 is model A, partIndex 1 is model B. The two ranges never
    // overlap, so the footer reports a single monotonic ensemble progress.
    const auto reportMapped = [&] (const juce::String& stage, float workerProgress, const juce::String& message)
    {
        const auto overall = progressBase + progressSpan * juce::jlimit (0.0f, 1.0f, workerProgress);
        const auto text = message.isNotEmpty() ? message : juce::String ("Working on Metal");
        session->reportJobProgress (jobId, stage, overall, info.name + "  /  " + text);
    };

    session->reportJobProgress (jobId, "preparing", progressBase, "Starting " + info.name);
    bool sawCompletePart = false;
    bool partError = false;
    juce::String partErrorTitle;
    juce::String partErrorDetail;
    DrainedLog stdoutLog;
    DrainedLog stderrLog;
    const auto handleLine = [&] (const juce::String& line)
    {
        if (! line.startsWith (eventPrefix))
            return;
        const auto event = juce::JSON::parse (line.substring (static_cast<int> (std::strlen (eventPrefix))));
        auto* object = event.getDynamicObject();
        if (object == nullptr)
            return;
        const auto type = json::prop (object, "type", {}).toString();
        if (type == "progress")
        {
            reportMapped (json::prop (object, "stage", {}).toString(),
                          static_cast<float> (json::prop (object, "progress", 0.0)),
                          json::prop (object, "message", {}).toString());
        }
        else if (type == "environment")
        {
            const auto version = json::prop (object, "mlxVersion", {}).toString();
            const auto deviceName = json::prop (object, "device", {}).toString();
            if (deviceName == "cpu-accelerate")
                session->noteEnvironment (jobId, "Native C++ - Accelerate CPU");
            else
                session->noteEnvironment (jobId, version.isNotEmpty() ? "MLX " + version + " - Metal GPU" : "Metal GPU");
        }
        else if (type == "error")
        {
            partError = true;
            partErrorTitle = json::prop (object, "message", "Worker error").toString();
            partErrorDetail = json::prop (object, "detail", {}).toString();
        }
        else if (type == "waveform")
        {
            if (auto overview = WaveformOverview::fromLiveEvent (*object))
                session->acceptWorkerWaveform (jobId, std::move (overview));
        }
        else if (type == "complete")
        {
            sawCompletePart = true;
        }
    };

    while (child.isRunning())
    {
        if (isCancellationRequested() || threadShouldExit())
            break;
        drainLog (stdoutLog, stdoutFile);
        for (const auto& line : stdoutLog.lines)
            handleLine (line);
        drainLog (stderrLog, stderrFile);
        stderrLog.lines.clear();
        wait (75);
    }

    drainLog (stdoutLog, stdoutFile);
    for (const auto& line : stdoutLog.lines)
        handleLine (line);
    drainLog (stderrLog, stderrFile);
    stderrLog.lines.clear();

    if (isCancellationRequested() || threadShouldExit())
    {
        if (child.isRunning())
            child.kill();
        for (int i = 0; i < 60 && child.isRunning(); ++i)
            wait (50);
        cancelled = true;
        return false;
    }

    const auto exitCode = child.getExitCode();
    const auto manifestFile = partDirectory.getChildFile ("manifest.json");
    if (! sawCompletePart || partError || ! manifestFile.existsAsFile())
    {
        errorTitle = partErrorTitle.isNotEmpty() ? info.name + " failed: " + partErrorTitle
                                                 : info.name + " did not complete";
        auto detail = partErrorDetail;
        if (detail.isEmpty())
        {
            const auto errorFile = partDirectory.getChildFile ("error.json");
            if (errorFile.existsAsFile())
            {
                const auto errorJson = juce::JSON::parse (errorFile.loadFileAsString());
                detail = json::prop (errorJson, "detail", json::prop (errorJson, "message", {})).toString();
            }
        }
        if (detail.isEmpty())
            detail = "Worker exit code: " + juce::String (static_cast<int> (exitCode));
        detail += "\n\nWorker log: " + stderrFile.getFullPathName();
        errorDetail = detail;
        return false;
    }

    juce::ignoreUnused (partIndex);
    return true;
}

void SeparationJob::runEnsemble()
{
    std::array<const ModelInfo*, 2> models { ModelCatalog::find (ensemblePlan.modelAId),
                                              ModelCatalog::find (ensemblePlan.modelBId) };
    const bool sameEnsembleGroup = models[0] != nullptr && models[1] != nullptr
                                   && models[0]->groupId == models[1]->groupId
                                   && ModelCatalog::groupSupportsEnsemble (models[0]->groupId);
    for (size_t i = 0; i < models.size(); ++i)
    {
        if (models[i] == nullptr || ! sameEnsembleGroup || ! ModelCatalog::isEnsembleEligible (*models[i]))
        {
            fail ("Ensemble models are unavailable",
                  "Stemline could only ensemble compatible models from the same group. Choose two models in the 4-stem group's Ensemble tab.");
            return;
        }
        juce::String reason;
        if (! session->isModelInstalled (models[i]->id, &reason))
        {
            fail ("Model not installed", reason);
            return;
        }
    }

    const auto targetRate = static_cast<int> (std::llround (clip.renderSampleRate > 0.0 ? clip.renderSampleRate : sourceReader->sampleRate));
    const auto sourceRate = static_cast<double> (sourceReader->sampleRate);
    const auto targetFrames = juce::jmax<juce::int64> (1, static_cast<juce::int64> (std::llround (static_cast<double> (sourceReader->lengthInSamples) * static_cast<double> (targetRate) / sourceRate)));

    std::array<std::shared_ptr<RenderCache>, 2> partCaches;
    auto inferenceSeconds = 0.0;
    const auto abortWork = [this]
    {
        return isCancellationRequested() || threadShouldExit();
    };
    for (int index = 0; index < 2; ++index)
    {
        if (isCancellationRequested())
        {
            jobDir.deleteRecursively();
            session->finishCancelled (jobId);
            return;
        }
        const auto* info = models[static_cast<size_t> (index)];
        const auto partDirectory = jobDir.getChildFile ("parts").getChildFile (info->id);
        if (! partDirectory.createDirectory())
        {
            fail ("Could not create the ensemble workspace",
                  "Check write permissions for " + jobDir.getFullPathName());
            return;
        }
        const auto progressBase = index == 0 ? 0.08f : 0.53f;
        const auto progressSpan = index == 0 ? 0.44f : 0.435f;
        juce::String partTitle, partDetail;
        bool cancelled = false;
        const auto modelStartMs = juce::Time::getMillisecondCounterHiRes();
        if (! runEnsembleModel (*info, index, partDirectory, progressBase, progressSpan,
                                targetRate, targetFrames, partTitle, partDetail, cancelled))
        {
            if (cancelled || isCancellationRequested())
            {
                forceKillChild();
                jobDir.deleteRecursively();
                session->finishCancelled (jobId);
            }
            else
            {
                fail (partTitle, partDetail);
            }
            return;
        }
        inferenceSeconds += (juce::Time::getMillisecondCounterHiRes() - modelStartMs) / 1000.0;
        juce::String loadError;
        session->reportJobProgress (jobId, "finalizing", index == 0 ? 0.525f : 0.97f,
                                    "Loading " + info->name + " stems");
        auto loadedPart = RenderCache::loadFromJobDirectory (partDirectory, loadError, abortWork);
        if (loadedPart == nullptr)
        {
            if (isCancellationRequested())
            {
                jobDir.deleteRecursively();
                session->finishCancelled (jobId);
            }
            else
            {
                fail ("Could not load " + info->name + " stems", loadError);
            }
            return;
        }
        partCaches[static_cast<size_t> (index)] = std::move (loadedPart);
    }

    if (isCancellationRequested())
    {
        jobDir.deleteRecursively();
        session->finishCancelled (jobId);
        return;
    }

    session->reportJobProgress (jobId, "finalizing", 0.985f,
                                "Blending " + models[0]->name + " + " + models[1]->name
                                    + "  /  " + formatEnsembleSplit (ensemblePlan.mixAmount));
    juce::String error;
    std::shared_ptr<RenderCache> blendedCache;
    if (! writeEnsembleResult (*partCaches[0], *partCaches[1], ensemblePlan.mixAmount,
                               jobDir, inferenceSeconds, error, &blendedCache, abortWork,
                               [this] { return beginCommit(); }))
    {
        if (isCancellationRequested())
        {
            jobDir.deleteRecursively();
            session->finishCancelled (jobId);
        }
        else
        {
            fail ("Could not blend ensemble stems", error);
        }
        return;
    }
    if (blendedCache == nullptr)
    {
        fail ("Could not publish ensemble stems", "The ensemble writer did not return a readable result.");
        return;
    }
    // writeEnsembleResult() built the published cache in memory, wrote a
    // complete manifest generation and crossed the atomic commit claim before
    // renaming it. The cache is ready to publish without another decode.
    partCaches = {};
    session->completeJob (jobId, blendedCache);
}

void SeparationJob::runReblend()
{
    const auto base = reblendBase;
    if (base == nullptr || ! base->isEnsemble)
    {
        fail ("Cannot re-blend mix", "No ensemble result is available to update.");
        return;
    }
    if (! base->hasUsableEnsembleParts())
    {
        fail ("Cannot re-blend mix",
              "The retained single-model results for this ensemble are missing. Run Separate clip to render both models again.");
        return;
    }
    session->reportJobProgress (jobId, "blending", 0.05f, "Loading cached model stems for re-blend");
    if (isCancellationRequested())
    {
        session->finishCancelled (jobId);
        return;
    }

    juce::String error;
    const auto abortWork = [this]
    {
        return isCancellationRequested() || threadShouldExit();
    };
    auto partA = RenderCache::loadFromJobDirectory (juce::File (base->ensemblePartDirA), error, abortWork);
    if (partA == nullptr)
    {
        if (isCancellationRequested())
            session->finishCancelled (jobId);
        else
            fail ("Could not load cached model stems", error);
        return;
    }
    auto partB = RenderCache::loadFromJobDirectory (juce::File (base->ensemblePartDirB), error, abortWork);
    if (partB == nullptr)
    {
        if (isCancellationRequested())
            session->finishCancelled (jobId);
        else
            fail ("Could not load cached model stems", error);
        return;
    }
    if (isCancellationRequested())
    {
        session->finishCancelled (jobId);
        return;
    }

    const auto mix = clampEnsembleMix (reblendMix);
    session->reportJobProgress (jobId, "blending", 0.3f,
                                "Re-blending cached stems  /  " + formatEnsembleSplit (mix));
    const auto inferenceSeconds = base->ensembleInferenceSeconds > 0.0 ? base->ensembleInferenceSeconds : base->elapsedSeconds;
    std::shared_ptr<RenderCache> blendedCache;
    if (! writeEnsembleResult (*partA, *partB, mix, juce::File (base->jobDir), inferenceSeconds, error,
                               &blendedCache, abortWork,
                               [this] { return beginCommit(); }))
    {
        if (isCancellationRequested())
            session->finishCancelled (jobId);
        else
            fail ("Could not re-blend ensemble stems", error);
        return;
    }
    if (blendedCache == nullptr)
    {
        fail ("Could not publish re-blended stems", "The ensemble writer did not return a readable result.");
        return;
    }

    partA.reset();
    partB.reset();
    // The manifest rename was the atomic commit. Remove only now-unreferenced
    // old-generation stem files; old mix exports/drop hard links stay valid.
    const auto stemsDir = juce::File (base->jobDir).getChildFile ("stems");
    for (const auto& oldStem : base->stems)
    {
        if (! oldStem.sourceFile.existsAsFile() || ! oldStem.sourceFile.isAChildOf (stemsDir))
            continue;
        const auto stillCurrent = std::any_of (blendedCache->stems.begin(), blendedCache->stems.end(),
                                               [&oldStem] (const StemBuffer& current)
                                               {
                                                   return current.sourceFile == oldStem.sourceFile;
                                               });
        if (! stillCurrent)
            oldStem.sourceFile.deleteFile();
    }
    const auto message = "Mix updated  /  " + formatEnsembleSplit (blendedCache->ensembleMix)
                       + "  /  " + formatBlendTime (blendedCache->ensembleBlendSeconds);
    session->completeJob (jobId, blendedCache, message);
}

bool SeparationJob::exportInputToWav (const juce::File& destination, juce::String& error)
{
    destination.deleteFile();
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> stream (destination.createOutputStream().release());
    if (stream == nullptr)
    {
        error = "Could not open " + destination.getFullPathName() + " for writing.";
        return false;
    }
    auto options = juce::AudioFormatWriterOptions {}
                       .withSampleRate (sourceReader->sampleRate)
                       .withNumChannels (static_cast<int> (sourceReader->numChannels))
                       .withBitsPerSample (32)
                       .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint);
    auto writer = wav.createWriterFor (stream, options);
    if (writer == nullptr)
    {
        error = "Could not create the temporary float WAV for the ARA source.";
        return false;
    }

    constexpr int blockSize = 32768;
    const auto totalFrames = sourceReader->lengthInSamples;
    const auto channels = static_cast<int> (sourceReader->numChannels);
    juce::AudioBuffer<float> block (channels, blockSize);
    for (juce::int64 start = 0; start < totalFrames; start += blockSize)
    {
        if (isCancellationRequested() || threadShouldExit())
            return false;
        const auto count = static_cast<int> (juce::jmin<juce::int64> (blockSize, totalFrames - start));
        block.clear();
        if (! sourceReader->read (&block, 0, count, start, true, true))
        {
            error = "The ARA host refused a sample read. Make sure the host is in ARA mode and the item's audio is online and accessible, then try again.";
            return false;
        }
        if (! writer->writeFromAudioSampleBuffer (block, 0, count))
        {
            error = "Could not write the temporary input WAV. The disk may be full.";
            return false;
        }
        const auto fraction = static_cast<float> (static_cast<double> (start + count) / static_cast<double> (totalFrames));
        session->reportJobProgress (jobId, "preparing", 0.02f + 0.05f * fraction, "Snapshotting clip for offline processing");
    }
    writer.reset();
    stream.reset();
    return true;
}

bool SeparationJob::writeRequest (juce::String& error)
{
    const auto settings = session->getSettings();
    // The job's model is captured in the status at beginJob(). The user may
    // choose a different model for the next run while this job is starting.
    const auto* info = ModelCatalog::find (session->getStatus().modelId);
    if (info == nullptr)
    {
        error = "No model is selected.";
        return false;
    }

    juce::String modelProblem;
    if (! session->isModelInstalled (info->id, &modelProblem))
    {
        error = modelProblem;
        return false;
    }

    const auto fork = juce::File (settings.resolvedForkPath());
    const auto nativeWeightsFile = session->weightsFile (*info).getSiblingFile ("native.safetensors");
    const auto nativeHelper = nativeHelperFor (info->architecture);
    const bool nativeJob = isNativeArchitecture (info->architecture)
                        && nativeWeightsFile.existsAsFile() && nativeHelper.existsAsFile();
    if (! nativeJob)
    {
        const auto python = juce::File (settings.resolvedPythonPath());
        if (! python.existsAsFile())
        {
            error = "Packaged Metal runtime is missing at " + python.getFullPathName() + ". Run scripts/install_local.sh to install Stemline's self-contained backend.";
            return false;
        }
        const auto worker = juce::File (settings.resolvedWorkerPath());
        if (! worker.existsAsFile())
        {
            error = "Packaged worker is missing at " + worker.getFullPathName() + ". Reinstall Stemline with scripts/install_local.sh.";
            return false;
        }
        if (! fork.getChildFile ("utils/mlx_engine.py").existsAsFile())
        {
            error = "Packaged MLX engine is missing at " + fork.getFullPathName() + ". Reinstall Stemline with scripts/install_local.sh.";
            return false;
        }
    }

    const auto targetSampleRate = static_cast<int> (std::llround (clip.renderSampleRate > 0.0 ? clip.renderSampleRate : sourceReader->sampleRate));
    const auto sourceSampleRate = static_cast<int> (std::llround (sourceReader->sampleRate));
    auto targetFrameCount = static_cast<juce::int64> (std::llround (static_cast<double> (sourceReader->lengthInSamples) * static_cast<double> (targetSampleRate) / static_cast<double> (sourceSampleRate)));
    targetFrameCount = juce::jmax<juce::int64> (1, targetFrameCount);

    auto* root = new juce::DynamicObject();
    root->setProperty ("jobId", jobId);
    root->setProperty ("jobDir", jobDir.getFullPathName());
    root->setProperty ("inputPath", jobDir.getChildFile ("input.wav").getFullPathName());
    root->setProperty ("forkPath", nativeJob ? "native-mlx-cpp" : fork.getFullPathName());
    root->setProperty ("modelId", info->id);
    root->setProperty ("modelName", info->name);
    root->setProperty ("modelType", info->architecture);
    root->setProperty ("configPath", session->configFile (*info).getFullPathName());
    root->setProperty ("checkpointPath", session->weightsFile (*info).getFullPathName());
    root->setProperty ("outputSampleRate", targetSampleRate);
    root->setProperty ("frameCount", static_cast<juce::int64> (targetFrameCount));
    root->setProperty ("sourceFrameCount", sourceReader->lengthInSamples);
    root->setProperty ("bigshifts", info->bigshifts);

    requestFile = jobDir.getChildFile ("request.json");
    if (! requestFile.replaceWithText (juce::JSON::toString (juce::var (root), true)))
    {
        error = "Could not write the worker request to " + requestFile.getFullPathName();
        return false;
    }
    return true;
}

void SeparationJob::handleEventLine (const juce::String& line)
{
    if (! line.startsWith (eventPrefix))
        return;
    const auto event = juce::JSON::parse (line.substring (static_cast<int> (std::strlen (eventPrefix))));
    auto* object = event.getDynamicObject();
    if (object == nullptr)
        return;
    const auto type = json::prop (object, "type", {}).toString();
    if (type == "progress")
    {
        session->reportJobProgress (jobId,
                                    json::prop (object, "stage", {}).toString(),
                                    static_cast<float> (json::prop (object, "progress", 0.0)),
                                    json::prop (object, "message", {}).toString());
    }
    else if (type == "environment")
    {
        const auto version = json::prop (object, "mlxVersion", {}).toString();
        const auto deviceName = json::prop (object, "device", {}).toString();
        if (deviceName == "cpu-accelerate")
            session->noteEnvironment (jobId, "Native C++ - Accelerate CPU");
        else
            session->noteEnvironment (jobId, version.isNotEmpty() ? "MLX " + version + " - Metal GPU" : "Metal GPU");
    }
    else if (type == "error")
    {
        workerError = json::prop (object, "message", "Worker error").toString();
        workerErrorDetail = json::prop (object, "detail", {}).toString();
    }
    else if (type == "waveform")
    {
        if (auto overview = WaveformOverview::fromLiveEvent (*object))
            session->acceptWorkerWaveform (jobId, std::move (overview));
    }
    else if (type == "complete")
    {
        sawComplete = true;
    }
}
} // namespace stemline
