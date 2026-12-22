#include "Engine/RenderCache.h"
#include "JsonUtils.h"

#include "AppPaths.h"

#include <juce_audio_formats/juce_audio_formats.h>

namespace stemline
{
const StemBuffer* RenderCache::findStem (const juce::String& stemId) const noexcept
{
    for (const auto& stem : stems)
        if (stem.id == stemId)
            return &stem;
    return nullptr;
}

bool RenderCache::hasUsableEnsembleParts() const noexcept
{
    if (! isEnsemble || ensemblePartDirA.isEmpty() || ensemblePartDirB.isEmpty())
        return false;
    const auto partA = juce::File (ensemblePartDirA);
    const auto partB = juce::File (ensemblePartDirB);
    return partA.getChildFile ("manifest.json").existsAsFile()
        && partB.getChildFile ("manifest.json").existsAsFile();
}

std::shared_ptr<RenderCache> RenderCache::loadFromJobDirectory (const juce::File& jobDir,
                                                                juce::String& error,
                                                                const std::function<bool()>& shouldAbort)
{
    error.clear();
    const auto aborted = [&shouldAbort] { return shouldAbort && shouldAbort(); };
    if (aborted())
    {
        error = "Loading stems was cancelled.";
        return nullptr;
    }

    const auto manifestFile = jobDir.getChildFile ("manifest.json");
    if (! manifestFile.existsAsFile())
    {
        error = "The worker did not leave a manifest in " + jobDir.getFullPathName();
        return nullptr;
    }

    const auto manifest = juce::JSON::parse (manifestFile.loadFileAsString());
    if (static_cast<int> (json::prop (manifest, "schema", 0)) != 1)
    {
        error = "Unsupported result manifest schema.";
        return nullptr;
    }
    const auto deviceName = json::prop (manifest, "device", {}).toString();
    if (deviceName != "mlx-metal" && deviceName != "cpu-accelerate")
    {
        error = "The result was not produced by the native Metal/MLX engine.";
        return nullptr;
    }

    auto cache = std::make_shared<RenderCache>();
    cache->jobDir = jobDir.getFullPathName();
    cache->manifestPath = manifestFile.getFullPathName();
    cache->modelId = json::prop (manifest, "modelId", {}).toString();
    cache->modelName = json::prop (manifest, "modelName", cache->modelId).toString();
    cache->architecture = json::prop (manifest, "modelType", {}).toString();
    cache->device = json::prop (manifest, "device", {}).toString();
    cache->sampleRate = static_cast<double> (json::prop (manifest, "sampleRate", 44100.0));
    cache->frameCount = static_cast<juce::int64> (json::prop (manifest, "frameCount", 0));
    cache->numChannels = static_cast<int> (json::prop (manifest, "channels", 2));
    cache->elapsedSeconds = static_cast<double> (json::prop (manifest, "elapsedSeconds", 0.0));
    cache->sourceSampleRate = static_cast<double> (json::prop (manifest, "sourceSampleRate", cache->sampleRate));
    cache->sourceFrameCount = static_cast<juce::int64> (json::prop (manifest, "sourceFrameCount", cache->frameCount));

    if (auto* ensemble = json::prop (manifest, "ensemble", {}).getDynamicObject())
    {
        cache->isEnsemble = true;
        cache->ensembleMix = static_cast<float> (json::prop (ensemble, "mix", 0.5));
        cache->ensembleModelAId = json::prop (ensemble, "modelAId", {}).toString();
        cache->ensembleModelBId = json::prop (ensemble, "modelBId", {}).toString();
        cache->ensembleModelAName = json::prop (ensemble, "modelAName", cache->ensembleModelAId).toString();
        cache->ensembleModelBName = json::prop (ensemble, "modelBName", cache->ensembleModelBId).toString();
        cache->ensembleInferenceSeconds = static_cast<double> (json::prop (ensemble, "inferenceSeconds", 0.0));
        cache->ensembleBlendSeconds = static_cast<double> (json::prop (ensemble, "blendSeconds", 0.0));
        const auto resolvePart = [&jobDir] (const juce::String& relative)
        {
            if (relative.isEmpty())
                return juce::String();
            if (juce::File::isAbsolutePath (relative))
                return juce::File (relative).getFullPathName();
            return jobDir.getChildFile (relative).getFullPathName();
        };
        cache->ensemblePartDirA = resolvePart (json::prop (ensemble, "partDirA", {}).toString());
        cache->ensemblePartDirB = resolvePart (json::prop (ensemble, "partDirB", {}).toString());
    }

    const auto* stems = json::prop (manifest, "stems", {}).getArray();
    if (stems == nullptr || stems->isEmpty() || cache->frameCount <= 0 || cache->numChannels <= 0)
    {
        error = "The result manifest contains no usable stems.";
        return nullptr;
    }

    // Stem WAVs can be many minutes long. Decode them in bounded chunks and
    // poll shouldAbort between stems and before every chunk so cancelling a
    // job does not have to wait for a full stem (let alone all of them) and a
    // shutdown can stop promptly instead of holding the worker thread.
    constexpr int decodeChunkFrames = 16384;
    juce::WavAudioFormat wav;
    for (const auto& entry : *stems)
    {
        if (aborted())
        {
            error = "Loading stems was cancelled.";
            return nullptr;
        }

        StemBuffer stem;
        stem.id = json::prop (entry, "id", {}).toString().toLowerCase();
        stem.label = json::prop (entry, "label", displayStemName (stem.id)).toString();
        stem.mixIndex = canonicalStemIndex (stem.id);
        stem.peak = static_cast<float> (json::prop (entry, "peak", 0.0));
        if (stem.mixIndex < 0)
        {
            error = "The result includes a stem Stemline does not know how to mix: " + stem.id;
            return nullptr;
        }

        const auto relativeFile = json::prop (entry, "file", {}).toString();
        const auto audioFile = jobDir.getChildFile (relativeFile).getLinkedTarget();
        if (! audioFile.existsAsFile() || ! audioFile.isAChildOf (jobDir.getLinkedTarget()))
        {
            error = "A stem file is missing or outside the job directory: " + relativeFile;
            return nullptr;
        }

        std::unique_ptr<juce::AudioFormatReader> reader (wav.createReaderFor (audioFile.createInputStream().release(), true));
        if (reader == nullptr)
        {
            error = "Could not decode stem WAV: " + audioFile.getFileName();
            return nullptr;
        }
        if (! juce::exactlyEqual (reader->sampleRate, cache->sampleRate)
            || static_cast<juce::int64> (reader->lengthInSamples) != cache->frameCount
            || static_cast<int> (reader->numChannels) != cache->numChannels)
        {
            error = "Stem '" + stem.id + "' does not match the format declared in the manifest.";
            return nullptr;
        }
        if (cache->frameCount > std::numeric_limits<int>::max())
        {
            error = "The clip is too long for this in-memory playback cache.";
            return nullptr;
        }

        stem.audio.setSize (cache->numChannels, static_cast<int> (cache->frameCount));
        for (juce::int64 start = 0; start < cache->frameCount; start += decodeChunkFrames)
        {
            if (aborted())
            {
                error = "Loading stems was cancelled.";
                return nullptr;
            }
            const auto chunkFrames = static_cast<int> (juce::jmin<juce::int64> (decodeChunkFrames, cache->frameCount - start));
            // destStartSample must advance with the reader position: reading
            // every chunk into offset 0 would overwrite the start of the stem.
            if (! reader->read (&stem.audio, static_cast<int> (start), chunkFrames, start, true, true))
            {
                error = "Could not read samples from stem WAV: " + audioFile.getFileName();
                return nullptr;
            }
        }
        stem.sourceFile = audioFile;
        cache->stems.push_back (std::move (stem));
    }

    if (cache->sourceFrameCount <= 0)
        cache->sourceFrameCount = cache->frameCount;
    error.clear();
    return cache;
}
} // namespace stemline
