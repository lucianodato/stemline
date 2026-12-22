#include "Engine/EnsembleMixer.h"

#include "AppPaths.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace stemline
{
namespace
{
    struct StemBlend
    {
        juce::String id;
        const StemBuffer* a = nullptr;
        const StemBuffer* b = nullptr;
        float weightA = 0.0f;
        float weightB = 0.0f;
    };

    bool makeBlendPlan (const RenderCache& modelA,
                        const RenderCache& modelB,
                        float mix,
                        std::vector<StemBlend>& plan,
                        juce::String& error)
    {
        if (modelA.frameCount <= 0 || modelB.frameCount <= 0
            || modelA.numChannels <= 0 || modelB.numChannels <= 0)
        {
            error = "One of the model results is empty.";
            return false;
        }
        if (! juce::exactlyEqual (modelA.sampleRate, modelB.sampleRate))
        {
            error = "The two model results were rendered at different sample rates.";
            return false;
        }
        if (modelA.numChannels != modelB.numChannels)
        {
            error = "The two model results have different channel layouts.";
            return false;
        }
        if (modelA.frameCount != modelB.frameCount)
        {
            error = "The two model results have different lengths.";
            return false;
        }
        if (modelA.frameCount > std::numeric_limits<int>::max())
        {
            error = "The clip is too long to blend in memory.";
            return false;
        }

        mix = clampEnsembleMix (mix);
        plan.clear();
        for (int i = 0; i < numCanonicalStems; ++i)
        {
            const juce::String id (canonicalStemIds[i]);
            const auto* a = modelA.findStem (id);
            const auto* b = modelB.findStem (id);
            if (a == nullptr && b == nullptr)
                continue;

            if (a != nullptr && (a->audio.getNumSamples() < modelA.frameCount || a->audio.getNumChannels() < modelA.numChannels))
            {
                error = "The first model's '" + displayStemName (id) + "' stem is incomplete.";
                return false;
            }
            if (b != nullptr && (b->audio.getNumSamples() < modelB.frameCount || b->audio.getNumChannels() < modelB.numChannels))
            {
                error = "The second model's '" + displayStemName (id) + "' stem is incomplete.";
                return false;
            }

            StemBlend blend;
            blend.id = id;
            blend.a = a;
            blend.b = b;
            if (a != nullptr && b != nullptr)
            {
                blend.weightA = 1.0f - mix;
                blend.weightB = mix;
            }
            else if (a != nullptr)
            {
                // Re-normalized over the models that produced this stem.
                blend.weightA = 1.0f;
            }
            else
            {
                blend.weightB = 1.0f;
            }
            plan.push_back (std::move (blend));
        }

        if (plan.empty())
        {
            error = "The model results contain no stems to blend.";
            return false;
        }
        return true;
    }

    constexpr int mixChunkFrames = 16384;

    /** Renders one blended stem in bounded chunks. Returns false when
        shouldAbort fires; destination then holds only partial audio and must
        not be written or published.
    */
    bool renderBlend (const StemBlend& blend,
                      int numChannels,
                      int numFrames,
                      juce::AudioBuffer<float>& destination,
                      float& peak,
                      const std::function<bool()>& shouldAbort = {})
    {
        destination.setSize (numChannels, numFrames, false, false, true);
        destination.clear();
        const auto add = [&] (const StemBuffer* stem, float weight)
        {
            if (stem == nullptr || weight <= 0.0f)
                return true;
            const auto channels = stem->audio.getNumChannels();
            for (int start = 0; start < numFrames; start += mixChunkFrames)
            {
                if (shouldAbort && shouldAbort())
                    return false;
                const auto count = juce::jmin (mixChunkFrames, numFrames - start);
                for (int channel = 0; channel < numChannels; ++channel)
                    destination.addFrom (channel, start, stem->audio, channel % channels, start, count, weight);
            }
            return true;
        };
        if (! add (blend.a, blend.weightA))
            return false;
        if (! add (blend.b, blend.weightB))
            return false;

        auto magnitude = 0.0f;
        for (int channel = 0; channel < numChannels; ++channel)
            magnitude = juce::jmax (magnitude, destination.getMagnitude (channel, 0, numFrames));
        peak = magnitude;
        return true;
    }

    bool writeFloatWav (const juce::File& file,
                        const juce::AudioBuffer<float>& audio,
                        double sampleRate,
                        const std::function<bool()>& shouldAbort,
                        juce::String& error)
    {
        const auto parent = file.getParentDirectory();
        if (! parent.isDirectory() && ! parent.createDirectory())
        {
            error = "Could not create the ensemble stems folder " + parent.getFullPathName();
            return false;
        }
        file.deleteFile();
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::OutputStream> stream (file.createOutputStream().release());
        if (stream == nullptr)
        {
            error = "Could not open " + file.getFullPathName() + " for writing.";
            return false;
        }
        auto options = juce::AudioFormatWriterOptions {}
                           .withSampleRate (sampleRate)
                           .withNumChannels (audio.getNumChannels())
                           .withBitsPerSample (32)
                           .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint);
        auto writer = wav.createWriterFor (stream, options);
        if (writer == nullptr)
        {
            stream.reset();
            file.deleteFile();
            error = "Could not create the float WAV for " + file.getFileName();
            return false;
        }

        const auto totalFrames = audio.getNumSamples();
        for (int start = 0; start < totalFrames; start += mixChunkFrames)
        {
            if (shouldAbort && shouldAbort())
            {
                writer.reset();
                stream.reset();
                error = "Cancelled";
                return false;
            }
            const auto count = juce::jmin (mixChunkFrames, totalFrames - start);
            if (! writer->writeFromAudioSampleBuffer (audio, start, count))
            {
                writer.reset();
                stream.reset();
                error = "Could not write the blended audio to " + file.getFullPathName();
                return false;
            }
        }
        writer->flush();
        writer.reset();
        stream.reset();
        return true;
    }
}

float clampEnsembleMix (float mix) noexcept
{
    if (! std::isfinite (mix))
        return 0.5f;
    return juce::jlimit (0.0f, 1.0f, mix);
}

juce::String formatEnsembleSplit (float mix)
{
    const auto shareB = juce::roundToInt (clampEnsembleMix (mix) * 100.0f);
    const auto shareA = 100 - shareB;
    return "A " + juce::String (shareA) + "%  /  B " + juce::String (shareB) + "%";
}

juce::String ensembleDisplayName (const juce::String& modelAName, const juce::String& modelBName)
{
    return "Ensemble (" + modelAName + " + " + modelBName + ")";
}

EnsembleBlendState evaluateEnsembleBlendState (const EnsembleBlendContext& context)
{
    EnsembleBlendState state;
    state.ensembleMode = context.ensembleSelected;
    state.targetModelAId = context.targetModelAId;
    state.targetModelBId = context.targetModelBId;
    state.targetMix = clampEnsembleMix (context.targetMix);

    if (const auto* loaded = context.loadedResult)
    {
        state.hasLoadedResult = true;
        state.loadedModelName = loaded->modelName.isNotEmpty() ? loaded->modelName
                                                               : (loaded->modelId.isNotEmpty() ? loaded->modelId : juce::String ("Stems"));
        state.loadedIsEnsemble = loaded->isEnsemble;
        if (loaded->isEnsemble)
        {
            state.loadedModelAId = loaded->ensembleModelAId;
            state.loadedModelBId = loaded->ensembleModelBId;
            state.loadedModelAName = loaded->ensembleModelAName.isNotEmpty() ? loaded->ensembleModelAName
                                                                             : loaded->ensembleModelAId;
            state.loadedModelBName = loaded->ensembleModelBName.isNotEmpty() ? loaded->ensembleModelBName
                                                                             : loaded->ensembleModelBId;
            state.loadedMix = clampEnsembleMix (loaded->ensembleMix);
            state.partsUsable = loaded->hasUsableEnsembleParts();
        }
    }

    // Target/applied comparisons only make sense while Ensemble is selected.
    // The loaded identity above stays populated so callers can still describe
    // whatever result remains loaded outside ensemble mode.
    if (! state.ensembleMode)
        return state;

    state.samePair = state.loadedIsEnsemble
                     && state.loadedModelAId == state.targetModelAId
                     && state.loadedModelBId == state.targetModelBId;
    state.targetApplied = state.samePair
                          && std::abs (state.loadedMix - state.targetMix) <= ensembleMixTolerance;
    state.pending = state.hasLoadedResult && ! state.targetApplied;
    state.reblendNeeded = state.samePair && ! state.targetApplied;
    state.reblendPossible = state.reblendNeeded && state.partsUsable;
    state.reblendFailed = state.reblendPossible && context.lastAttemptFailed;
    // A failed local re-blend is not silently retried on the same target; the
    // primary action becomes a full separation, which also repairs bad parts.
    state.canApplyMix = state.reblendPossible && ! state.reblendFailed;
    state.autoReblendEligible = state.canApplyMix
                                && ! context.busy
                                && context.backendReady
                                && ! context.autoAttemptSpent;
    state.separateRequired = ! state.targetApplied && ! state.canApplyMix;
    return state;
}

std::shared_ptr<RenderCache> blendEnsembleCaches (const RenderCache& modelA,
                                                   const RenderCache& modelB,
                                                   float mix,
                                                   juce::String& error)
{
    std::vector<StemBlend> plan;
    if (! makeBlendPlan (modelA, modelB, mix, plan, error))
        return nullptr;

    mix = clampEnsembleMix (mix);
    auto blended = std::make_shared<RenderCache>();
    blended->modelId = ensembleModelId;
    blended->modelName = ensembleDisplayName (modelA.modelName.isNotEmpty() ? modelA.modelName : modelA.modelId,
                                              modelB.modelName.isNotEmpty() ? modelB.modelName : modelB.modelId);
    blended->architecture = ensembleModelId;
    blended->device = modelA.device;
    blended->sampleRate = modelA.sampleRate;
    blended->frameCount = modelA.frameCount;
    blended->numChannels = modelA.numChannels;
    blended->sourceSampleRate = modelA.sourceSampleRate;
    blended->sourceFrameCount = modelA.sourceFrameCount;
    blended->elapsedSeconds = modelA.elapsedSeconds + modelB.elapsedSeconds;
    blended->isEnsemble = true;
    blended->ensembleMix = mix;
    blended->ensembleModelAId = modelA.modelId;
    blended->ensembleModelBId = modelB.modelId;
    blended->ensembleModelAName = modelA.modelName.isNotEmpty() ? modelA.modelName : modelA.modelId;
    blended->ensembleModelBName = modelB.modelName.isNotEmpty() ? modelB.modelName : modelB.modelId;
    blended->ensembleInferenceSeconds = modelA.elapsedSeconds + modelB.elapsedSeconds;

    for (const auto& entry : plan)
    {
        StemBuffer stem;
        stem.id = entry.id;
        stem.label = displayStemName (entry.id);
        stem.mixIndex = canonicalStemIndex (entry.id);
        renderBlend (entry, modelA.numChannels, static_cast<int> (modelA.frameCount), stem.audio, stem.peak);
        blended->stems.push_back (std::move (stem));
    }
    return blended;
}

bool writeEnsembleResult (const RenderCache& modelA,
                          const RenderCache& modelB,
                          float mix,
                          const juce::File& outputDir,
                          double inferenceSeconds,
                          juce::String& error,
                          std::shared_ptr<RenderCache>* cacheOut,
                          const std::function<bool()>& shouldAbort,
                          const std::function<bool()>& beforeCommit)
{
    error.clear();
    const auto aborted = [&shouldAbort] { return shouldAbort && shouldAbort(); };
    if (aborted())
    {
        error = "Cancelled";
        return false;
    }

    const auto blendStart = juce::Time::getMillisecondCounterHiRes();
    std::vector<StemBlend> plan;
    if (! makeBlendPlan (modelA, modelB, mix, plan, error))
        return false;
    mix = clampEnsembleMix (mix);

    if (! outputDir.isDirectory() && ! outputDir.createDirectory())
    {
        error = "Could not create the ensemble job folder " + outputDir.getFullPathName();
        return false;
    }

    const auto nameA = modelA.modelName.isNotEmpty() ? modelA.modelName : modelA.modelId;
    const auto nameB = modelB.modelName.isNotEmpty() ? modelB.modelName : modelB.modelId;
    const auto stemsDir = outputDir.getChildFile ("stems");
    if (! stemsDir.isDirectory() && ! stemsDir.createDirectory())
    {
        error = "Could not create the ensemble stems folder " + stemsDir.getFullPathName();
        return false;
    }

    const auto manifestFile = outputDir.getChildFile ("manifest.json");
    // A manifest marks an already published generation. Re-blending it must
    // never overwrite the WAV files that manifest points at; fresh jobs keep
    // the fixed stems/<id>.wav layout for compatibility with existing jobs.
    const bool replacingExistingGeneration = manifestFile.existsAsFile();
    const auto jobDir = outputDir.getFullPathName();
    const auto partDirA = "parts/" + modelA.modelId;
    const auto partDirB = "parts/" + modelB.modelId;

    // One unique token per write names both the versioned stems and the temp
    // manifest, so concurrent/previous generations can never be confused.
    juce::String token;
    for (;;)
    {
        token = juce::Uuid().toString().removeCharacters ("-").substring (0, 16);
        bool collision = outputDir.getChildFile ("manifest.json." + token + ".tmp").exists();
        if (! collision && replacingExistingGeneration)
            for (const auto& entry : plan)
                if (stemsDir.getChildFile (entry.id + "." + token + ".wav").exists())
                {
                    collision = true;
                    break;
                }
        if (! collision)
            break;
    }
    const auto manifestTemp = outputDir.getChildFile ("manifest.json." + token + ".tmp");

    auto blended = std::make_shared<RenderCache>();
    blended->jobDir = jobDir;
    blended->manifestPath = manifestFile.getFullPathName();
    blended->modelId = ensembleModelId;
    blended->modelName = ensembleDisplayName (nameA, nameB);
    blended->architecture = ensembleModelId;
    blended->device = "mlx-metal";
    blended->sampleRate = modelA.sampleRate;
    blended->frameCount = modelA.frameCount;
    blended->numChannels = modelA.numChannels;
    blended->sourceSampleRate = modelA.sourceSampleRate;
    blended->sourceFrameCount = modelA.sourceFrameCount > 0 ? modelA.sourceFrameCount : modelA.frameCount;
    blended->isEnsemble = true;
    blended->ensembleMix = mix;
    blended->ensembleModelAId = modelA.modelId;
    blended->ensembleModelBId = modelB.modelId;
    blended->ensembleModelAName = nameA;
    blended->ensembleModelBName = nameB;
    blended->ensembleInferenceSeconds = inferenceSeconds;
    blended->ensemblePartDirA = outputDir.getChildFile (partDirA).getFullPathName();
    blended->ensemblePartDirB = outputDir.getChildFile (partDirB).getFullPathName();

    // Everything written by this call is recorded here and deleted if the
    // generation is not published. Files from the old manifest are never
    // touched, so cleaning up only these paths preserves the old generation.
    std::vector<juce::File> newStemFiles;
    const auto cleanupNewGeneration = [&newStemFiles, &manifestTemp]
    {
        for (const auto& file : newStemFiles)
            if (file.existsAsFile())
                file.deleteFile();
        if (manifestTemp.existsAsFile())
            manifestTemp.deleteFile();
    };

    juce::Array<juce::var> stemsArray;
    for (const auto& entry : plan)
    {
        if (aborted())
        {
            cleanupNewGeneration();
            error = "Cancelled";
            return false;
        }

        StemBuffer stem;
        stem.id = entry.id;
        stem.label = displayStemName (entry.id);
        stem.mixIndex = canonicalStemIndex (entry.id);
        if (! renderBlend (entry, modelA.numChannels, static_cast<int> (modelA.frameCount), stem.audio, stem.peak, shouldAbort))
        {
            cleanupNewGeneration();
            error = "Cancelled";
            return false;
        }

        const auto relativeFile = replacingExistingGeneration
                                      ? "stems/" + entry.id + "." + token + ".wav"
                                      : "stems/" + entry.id + ".wav";
        const auto targetFile = outputDir.getChildFile (relativeFile);
        stem.sourceFile = targetFile;
        newStemFiles.push_back (targetFile);
        if (! writeFloatWav (targetFile, stem.audio, modelA.sampleRate, shouldAbort, error))
        {
            if (error.isEmpty())
                error = "Cancelled";
            cleanupNewGeneration();
            return false;
        }

        auto* stemObject = new juce::DynamicObject();
        stemObject->setProperty ("id", entry.id);
        stemObject->setProperty ("label", stem.label);
        stemObject->setProperty ("file", relativeFile);
        stemObject->setProperty ("peak", static_cast<double> (stem.peak));
        stemObject->setProperty ("frames", modelA.frameCount);
        stemsArray.add (juce::var (stemObject));
        blended->stems.push_back (std::move (stem));
    }

    const auto blendSeconds = (juce::Time::getMillisecondCounterHiRes() - blendStart) / 1000.0;
    blended->ensembleBlendSeconds = blendSeconds;
    blended->elapsedSeconds = inferenceSeconds + blendSeconds;

    auto* ensemble = new juce::DynamicObject();
    ensemble->setProperty ("modelAId", modelA.modelId);
    ensemble->setProperty ("modelAName", nameA);
    ensemble->setProperty ("modelBId", modelB.modelId);
    ensemble->setProperty ("modelBName", nameB);
    ensemble->setProperty ("mix", static_cast<double> (mix));
    ensemble->setProperty ("modelAMix", static_cast<double> (1.0f - mix));
    ensemble->setProperty ("modelBMix", static_cast<double> (mix));
    ensemble->setProperty ("partDirA", partDirA);
    ensemble->setProperty ("partDirB", partDirB);
    ensemble->setProperty ("inferenceSeconds", inferenceSeconds);
    ensemble->setProperty ("blendSeconds", blendSeconds);

    auto* root = new juce::DynamicObject();
    root->setProperty ("schema", 1);
    root->setProperty ("workerVersion", "0.5.0-ensemble");
    root->setProperty ("jobId", outputDir.getFileName());
    root->setProperty ("modelId", blended->modelId);
    root->setProperty ("modelName", blended->modelName);
    root->setProperty ("modelType", blended->architecture);
    root->setProperty ("device", blended->device);
    root->setProperty ("sampleRate", blended->sampleRate);
    root->setProperty ("frameCount", blended->frameCount);
    root->setProperty ("channels", blended->numChannels);
    root->setProperty ("sourceSampleRate", blended->sourceSampleRate);
    root->setProperty ("sourceFrameCount", blended->sourceFrameCount);
    root->setProperty ("elapsedSeconds", blended->elapsedSeconds);
    root->setProperty ("stems", juce::var (stemsArray));
    root->setProperty ("ensemble", juce::var (ensemble));

    // Phase two: stage the complete manifest beside the published one. The
    // old manifest is untouched until the rename below, so any failure or
    // abort up to here leaves the previous generation valid and loadable.
    if (aborted())
    {
        cleanupNewGeneration();
        error = "Cancelled";
        return false;
    }
    // Write the temp manifest explicitly rather than via replaceWithText():
    // JUCE's replaceWithText() ignores a failed append and could publish an
    // empty/partial manifest, while FileOutputStream reports the write status
    // we need to fail closed before the commit.
    const auto manifestText = juce::JSON::toString (juce::var (root), true);
    bool manifestWritten = false;
    {
        juce::FileOutputStream output (manifestTemp);
        if (output.openedOk())
        {
            manifestWritten = output.writeText (manifestText, false, false, nullptr);
            output.flush();
            manifestWritten = manifestWritten && ! output.getStatus().failed();
        }
    }
    if (! manifestWritten)
    {
        cleanupNewGeneration();
        error = "Could not write the ensemble manifest to " + manifestTemp.getFullPathName();
        return false;
    }

    if (aborted())
    {
        cleanupNewGeneration();
        error = "Cancelled";
        return false;
    }
    if (beforeCommit && ! beforeCommit())
    {
        cleanupNewGeneration();
        error = "Cancelled";
        return false;
    }

    // Atomic commit. replaceFileIn() uses rename()/ReplaceFile so the old
    // manifest remains in place until the new one takes over in one step
    // (moveFileTo() would delete the destination first and open a gap).
    if (! manifestTemp.replaceFileIn (manifestFile))
    {
        cleanupNewGeneration();
        error = "Could not publish the ensemble manifest to " + manifestFile.getFullPathName();
        return false;
    }

    if (cacheOut != nullptr)
        *cacheOut = blended;
    error.clear();
    return true;
}
} // namespace stemline
