// Native unit tests for Stemline's additive ensemble blender and persisted
// ensemble settings. Built only when -DSTEMLINE_BUILD_TESTS=ON.

#include "Engine/EnsembleMixer.h"
#include "Engine/Session.h"
#include "JsonUtils.h"

#include <juce_events/juce_events.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <utility>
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

bool nearlyEqual (float a, float b, float tolerance = 1.0e-5f)
{
    return std::abs (a - b) <= tolerance;
}

/** Relative tolerance that also works for the larger sample magnitudes used
    by the chunk-boundary test (float ulp there is around 1e-6..1e-5). */
bool nearRelative (float a, float b, float tolerance = 1.0e-5f)
{
    return std::abs (a - b) <= tolerance * juce::jmax (1.0f, juce::jmax (std::abs (a), std::abs (b)));
}

std::shared_ptr<RenderCache> makeCache (const juce::String& modelId,
                                        const juce::String& modelName,
                                        std::initializer_list<const char*> stemIds,
                                        int frames,
                                        double sampleRate = 48000.0)
{
    auto cache = std::make_shared<RenderCache>();
    cache->modelId = modelId;
    cache->modelName = modelName;
    cache->architecture = modelId;
    cache->device = "mlx-metal";
    cache->sampleRate = sampleRate;
    cache->frameCount = frames;
    cache->numChannels = 2;
    cache->sourceSampleRate = sampleRate;
    cache->sourceFrameCount = frames;
    cache->elapsedSeconds = 1.25;
    int seed = static_cast<int> (modelId.hashCode() % 7) + 1;
    for (const auto* id : stemIds)
    {
        StemBuffer stem;
        stem.id = id;
        stem.label = displayStemName (id);
        stem.mixIndex = canonicalStemIndex (id);
        stem.audio.setSize (2, frames);
        for (int channel = 0; channel < 2; ++channel)
            for (int frame = 0; frame < frames; ++frame)
                stem.audio.setSample (channel, frame, static_cast<float> (seed + channel) * 0.1f
                                                      + static_cast<float> (frame) * 0.001f
                                                      + static_cast<float> (stem.mixIndex) * 0.25f);
        stem.peak = stem.audio.getMagnitude (0, frames);
        cache->stems.push_back (std::move (stem));
    }
    return cache;
}

using FileSnapshot = std::vector<std::pair<juce::String, juce::MemoryBlock>>;

juce::MemoryBlock readFileBytes (const juce::File& file)
{
    juce::MemoryBlock bytes;
    if (! file.loadFileAsData (bytes))
        bytes.setSize (0);
    return bytes;
}

/** Sorted paths of every file under directory, relative to it. */
juce::StringArray relativeFileList (const juce::File& directory)
{
    juce::Array<juce::File> files;
    directory.findChildFiles (files, juce::File::findFiles, true, "*");
    juce::StringArray relatives;
    for (const auto& file : files)
        relatives.add (file.getRelativePathFrom (directory).replaceCharacter ('\\', '/'));
    relatives.sort (false);
    return relatives;
}

FileSnapshot snapshotFiles (const juce::File& directory)
{
    FileSnapshot snapshot;
    for (const auto& relative : relativeFileList (directory))
        snapshot.emplace_back (relative, readFileBytes (directory.getChildFile (relative)));
    return snapshot;
}

bool snapshotMatches (const FileSnapshot& snapshot, const juce::File& directory)
{
    const auto current = snapshotFiles (directory);
    if (current.size() != snapshot.size())
        return false;
    for (size_t index = 0; index < snapshot.size(); ++index)
        if (current[index].first != snapshot[index].first
            || ! (current[index].second == snapshot[index].second))
            return false;
    return true;
}

/** Temp manifests are siblings named manifest.json.<token>.tmp. */
juce::StringArray tempManifestNames (const juce::File& jobDir)
{
    juce::Array<juce::File> files;
    jobDir.findChildFiles (files, juce::File::findFiles, false);
    juce::StringArray names;
    for (const auto& file : files)
    {
        const auto name = file.getFileName();
        if (name.startsWith ("manifest.json.") && name.endsWithIgnoreCase (".tmp"))
            names.add (name);
    }
    names.sort (false);
    return names;
}

/** Stems written by a re-blend: every WAV that is not a fixed legacy <id>.wav. */
juce::StringArray versionedStemNames (const juce::File& stemsDir)
{
    juce::StringArray names;
    for (const auto& relative : relativeFileList (stemsDir))
    {
        bool fixedName = false;
        for (const auto* id : { "vocals", "drums", "bass", "other" })
            if (relative == juce::String (id) + ".wav")
                fixedName = true;
        if (! fixedName)
            names.add (relative);
    }
    return names;
}

juce::StringArray manifestStemFiles (const juce::File& manifestFile)
{
    juce::StringArray files;
    const auto manifest = juce::JSON::parse (manifestFile.loadFileAsString());
    if (const auto* stems = json::prop (manifest, "stems", {}).getArray())
        for (const auto& entry : *stems)
            files.add (json::prop (entry, "file", {}).toString());
    return files;
}

/** Bytes of the fixed first-generation stems, used to prove a cancelled or
    vetoed re-blend leaves them byte-for-byte untouched. */
FileSnapshot fixedStemSnapshot (const juce::File& jobDir)
{
    FileSnapshot snapshot;
    for (const auto* id : { "vocals", "drums", "bass", "other" })
    {
        const auto relative = juce::String ("stems/") + id + ".wav";
        snapshot.emplace_back (relative, readFileBytes (jobDir.getChildFile (relative)));
    }
    return snapshot;
}

bool fixedStemsUnchanged (const FileSnapshot& fixedStems, const juce::File& jobDir)
{
    for (const auto& entry : fixedStems)
    {
        const auto file = jobDir.getChildFile (entry.first);
        if (! file.existsAsFile() || ! (readFileBytes (file) == entry.second))
            return false;
    }
    return true;
}

void checkCacheOutMetadata (const RenderCache& cache,
                            const juce::File& jobDir,
                            float mix,
                            double inferenceSeconds,
                            int expectedFrames)
{
    const auto manifestFile = jobDir.getChildFile ("manifest.json");
    CHECK (cache.isEnsemble);
    CHECK (cache.modelId == ensembleModelId);
    CHECK (cache.modelName == "Ensemble (HTDemucs 4 + SCNet Small)");
    CHECK (cache.architecture == ensembleModelId);
    CHECK (cache.device == "mlx-metal");
    CHECK (nearlyEqual (cache.ensembleMix, mix));
    CHECK (cache.ensembleModelAId == "htdemucs-4");
    CHECK (cache.ensembleModelBId == "scnet-small");
    CHECK (cache.ensembleModelAName == "HTDemucs 4");
    CHECK (cache.ensembleModelBName == "SCNet Small");
    CHECK (cache.jobDir == jobDir.getFullPathName());
    CHECK (cache.manifestPath == manifestFile.getFullPathName());
    CHECK (cache.sampleRate == 48000.0);
    CHECK (cache.frameCount == expectedFrames);
    CHECK (cache.numChannels == 2);
    CHECK (cache.sourceSampleRate == 48000.0);
    CHECK (cache.sourceFrameCount == expectedFrames);
    CHECK (cache.ensembleInferenceSeconds == inferenceSeconds);
    CHECK (cache.ensembleBlendSeconds >= 0.0);
    CHECK (nearlyEqual (static_cast<float> (cache.elapsedSeconds),
                        static_cast<float> (inferenceSeconds + cache.ensembleBlendSeconds)));
    CHECK (cache.ensemblePartDirA == jobDir.getChildFile ("parts/htdemucs-4").getFullPathName());
    CHECK (cache.ensemblePartDirB == jobDir.getChildFile ("parts/scnet-small").getFullPathName());
    CHECK (juce::File::isAbsolutePath (cache.ensemblePartDirA));
    CHECK (juce::File::isAbsolutePath (cache.ensemblePartDirB));
    CHECK (cache.stems.size() == 4);
}

/** A cacheOut produced in memory by writeEnsembleResult must agree with the
    manifest round-trip, including versioned sourceFile paths and samples. */
void checkLoadedMatchesCacheOut (const RenderCache& cacheOut, const RenderCache& loaded)
{
    CHECK (loaded.jobDir == cacheOut.jobDir);
    CHECK (loaded.manifestPath == cacheOut.manifestPath);
    CHECK (loaded.modelId == cacheOut.modelId);
    CHECK (loaded.modelName == cacheOut.modelName);
    CHECK (loaded.architecture == cacheOut.architecture);
    CHECK (loaded.device == cacheOut.device);
    CHECK (loaded.sampleRate == cacheOut.sampleRate);
    CHECK (loaded.frameCount == cacheOut.frameCount);
    CHECK (loaded.numChannels == cacheOut.numChannels);
    CHECK (loaded.sourceSampleRate == cacheOut.sourceSampleRate);
    CHECK (loaded.sourceFrameCount == cacheOut.sourceFrameCount);
    CHECK (loaded.isEnsemble == cacheOut.isEnsemble);
    CHECK (loaded.ensembleMix == cacheOut.ensembleMix);
    CHECK (loaded.ensembleModelAId == cacheOut.ensembleModelAId);
    CHECK (loaded.ensembleModelBId == cacheOut.ensembleModelBId);
    CHECK (loaded.ensembleModelAName == cacheOut.ensembleModelAName);
    CHECK (loaded.ensembleModelBName == cacheOut.ensembleModelBName);
    CHECK (loaded.ensemblePartDirA == cacheOut.ensemblePartDirA);
    CHECK (loaded.ensemblePartDirB == cacheOut.ensemblePartDirB);
    CHECK (loaded.ensembleInferenceSeconds == cacheOut.ensembleInferenceSeconds);
    CHECK (nearlyEqual (static_cast<float> (loaded.ensembleBlendSeconds),
                        static_cast<float> (cacheOut.ensembleBlendSeconds)));
    CHECK (nearlyEqual (static_cast<float> (loaded.elapsedSeconds),
                        static_cast<float> (cacheOut.elapsedSeconds)));
    CHECK (loaded.stems.size() == cacheOut.stems.size());
    if (loaded.stems.size() != cacheOut.stems.size())
        return;
    for (size_t index = 0; index < cacheOut.stems.size(); ++index)
    {
        const auto& expected = cacheOut.stems[index];
        const auto& actual = loaded.stems[index];
        CHECK (actual.id == expected.id);
        CHECK (actual.label == expected.label);
        CHECK (actual.mixIndex == expected.mixIndex);
        CHECK (actual.sourceFile == expected.sourceFile);
        CHECK (actual.sourceFile.existsAsFile());
        CHECK (nearlyEqual (actual.peak, expected.peak));
        CHECK (actual.audio.getNumChannels() == expected.audio.getNumChannels());
        CHECK (actual.audio.getNumSamples() == expected.audio.getNumSamples());
        if (actual.audio.getNumChannels() != expected.audio.getNumChannels()
            || actual.audio.getNumSamples() != expected.audio.getNumSamples())
            continue;
        bool allSamplesMatch = true;
        for (int channel = 0; channel < expected.audio.getNumChannels() && allSamplesMatch; ++channel)
            for (int frame = 0; frame < expected.audio.getNumSamples(); ++frame)
                if (! nearRelative (actual.audio.getSample (channel, frame),
                                    expected.audio.getSample (channel, frame), 1.0e-6f))
                {
                    allSamplesMatch = false;
                    break;
                }
        CHECK (allSamplesMatch);
    }
}

/** Loaded ensemble fixture with optional retained per-model parts on disk.
    The parts are only manifests: hasUsableEnsembleParts() checks their
    existence and the state helper never decodes the part audio.
*/
struct EnsembleFixture
{
    std::shared_ptr<RenderCache> modelA;
    std::shared_ptr<RenderCache> modelB;
    std::shared_ptr<RenderCache> loaded;
    juce::File partsRoot;

    EnsembleFixture (float loadedMix, bool includeParts = true, bool includeSecondPart = true)
    {
        modelA = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, 32);
        modelB = makeCache ("scnet-small", "SCNet Small", { "vocals", "drums", "bass", "other" }, 32);
        juce::String error;
        loaded = blendEnsembleCaches (*modelA, *modelB, loadedMix, error);
        jassert (loaded != nullptr);
        partsRoot = juce::File::getSpecialLocation (juce::File::tempDirectory)
                        .getChildFile ("stemline-ensemble-state-test-" + juce::Uuid().toString());
        if (! includeParts)
            return;
        const auto partA = partsRoot.getChildFile ("htdemucs-4");
        const auto partB = partsRoot.getChildFile ("scnet-small");
        partA.createDirectory();
        partA.getChildFile ("manifest.json").replaceWithText ("{}");
        if (includeSecondPart)
        {
            partB.createDirectory();
            partB.getChildFile ("manifest.json").replaceWithText ("{}");
        }
        loaded->ensemblePartDirA = partA.getFullPathName();
        loaded->ensemblePartDirB = partB.getFullPathName();
    }

    ~EnsembleFixture() { partsRoot.deleteRecursively(); }

    /** A newly published blend at mix that keeps the same retained parts, as a
        completed re-blend would leave behind for the next state evaluation.
    */
    std::shared_ptr<RenderCache> blendAt (float mix) const
    {
        juce::String error;
        auto result = blendEnsembleCaches (*modelA, *modelB, mix, error);
        if (result != nullptr)
        {
            result->ensemblePartDirA = loaded->ensemblePartDirA;
            result->ensemblePartDirB = loaded->ensemblePartDirB;
        }
        return result;
    }
};

EnsembleBlendContext makeBlendContext (const RenderCache* loaded,
                                       const juce::String& modelA,
                                       const juce::String& modelB,
                                       float mix,
                                       bool busy = false,
                                       bool backendReady = true,
                                       bool autoAttemptSpent = false,
                                       bool lastAttemptFailed = false)
{
    EnsembleBlendContext context;
    context.ensembleSelected = true;
    context.backendReady = backendReady;
    context.busy = busy;
    context.autoAttemptSpent = autoAttemptSpent;
    context.lastAttemptFailed = lastAttemptFailed;
    context.targetModelAId = modelA;
    context.targetModelBId = modelB;
    context.targetMix = mix;
    context.loadedResult = loaded;
    return context;
}

void testWeightedAdditiveBlend()
{
    auto a = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, 64);
    auto b = makeCache ("scnet-small", "SCNet Small", { "vocals", "drums", "bass", "other" }, 64);
    for (const auto mix : { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f })
    {
        juce::String error;
        const auto blended = blendEnsembleCaches (*a, *b, mix, error);
        CHECK (blended != nullptr);
        if (blended == nullptr)
            continue;
        CHECK (error.isEmpty());
        CHECK (blended->isEnsemble);
        CHECK (nearlyEqual (blended->ensembleMix, mix));
        CHECK (blended->modelId == ensembleModelId);
        CHECK (blended->modelName == "Ensemble (HTDemucs 4 + SCNet Small)");
        CHECK (blended->ensembleModelAId == "htdemucs-4");
        CHECK (blended->ensembleModelBId == "scnet-small");
        CHECK (blended->stems.size() == 4);
        CHECK (blended->sampleRate == a->sampleRate);
        CHECK (blended->frameCount == a->frameCount);
        for (const auto& stem : blended->stems)
        {
            const auto* originalA = a->findStem (stem.id);
            const auto* originalB = b->findStem (stem.id);
            CHECK (originalA != nullptr && originalB != nullptr);
            if (originalA == nullptr || originalB == nullptr)
                continue;
            for (int channel = 0; channel < 2; ++channel)
            {
                for (int frame = 0; frame < 64; ++frame)
                {
                    const auto expected = (1.0f - mix) * originalA->audio.getSample (channel, frame)
                                        + mix * originalB->audio.getSample (channel, frame);
                    CHECK (nearlyEqual (stem.audio.getSample (channel, frame), expected));
                }
            }
            CHECK (nearlyEqual (stem.peak, stem.audio.getMagnitude (0, 64)));
        }
    }
}

void testNormalisedWeightsForMissingStems()
{
    auto a = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, 32);
    auto b = makeCache ("bs-roformer-vocals", "BS-RoFormer Vocals", { "vocals", "other" }, 32);
    juce::String error;
    const auto blended = blendEnsembleCaches (*a, *b, 0.3f, error);
    CHECK (blended != nullptr);
    if (blended == nullptr)
        return;
    CHECK (blended->stems.size() == 4);
    for (const auto& stem : blended->stems)
    {
        const auto* originalA = a->findStem (stem.id);
        const auto* originalB = b->findStem (stem.id);
        for (int frame = 0; frame < 32; ++frame)
        {
            float expected = 0.0f;
            if (originalA != nullptr && originalB != nullptr)
                expected = 0.7f * originalA->audio.getSample (0, frame) + 0.3f * originalB->audio.getSample (0, frame);
            else if (originalA != nullptr)
                expected = originalA->audio.getSample (0, frame);
            else
                expected = originalB->audio.getSample (0, frame);
            CHECK (nearlyEqual (stem.audio.getSample (0, frame), expected));
        }
    }
}

void testRejectsMismatchedResults()
{
    auto a = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, 32);
    auto b = makeCache ("scnet-small", "SCNet Small", { "vocals", "drums", "bass", "other" }, 32, 44100.0);
    juce::String error;
    CHECK (blendEnsembleCaches (*a, *b, 0.5f, error) == nullptr);
    CHECK (error.isNotEmpty());

    auto c = makeCache ("scnet-small", "SCNet Small", { "vocals", "drums", "bass", "other" }, 16);
    error.clear();
    CHECK (blendEnsembleCaches (*a, *c, 0.5f, error) == nullptr);
    CHECK (error.isNotEmpty());
}

void testWriteAndReloadEnsembleResult()
{
    auto a = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, 48);
    auto b = makeCache ("scnet-small", "SCNet Small", { "vocals", "drums", "bass", "other" }, 48);
    const auto jobDir = juce::File::getSpecialLocation (juce::File::tempDirectory)
                            .getChildFile ("stemline-ensemble-test-" + juce::Uuid().toString());
    jobDir.createDirectory();
    juce::String error;
    CHECK (writeEnsembleResult (*a, *b, 0.6f, jobDir, 3.5, error));
    CHECK (error.isEmpty());
    const auto loaded = RenderCache::loadFromJobDirectory (jobDir, error);
    CHECK (loaded != nullptr);
    if (loaded != nullptr)
    {
        CHECK (loaded->isEnsemble);
        CHECK (nearlyEqual (loaded->ensembleMix, 0.6f));
        CHECK (loaded->modelId == ensembleModelId);
        CHECK (loaded->modelName == "Ensemble (HTDemucs 4 + SCNet Small)");
        CHECK (loaded->ensembleModelAId == "htdemucs-4");
        CHECK (loaded->ensembleModelBId == "scnet-small");
        CHECK (loaded->ensembleModelAName == "HTDemucs 4");
        CHECK (loaded->ensembleModelBName == "SCNet Small");
        CHECK (loaded->ensemblePartDirA == jobDir.getChildFile ("parts/htdemucs-4").getFullPathName());
        CHECK (loaded->ensemblePartDirB == jobDir.getChildFile ("parts/scnet-small").getFullPathName());
        CHECK (loaded->ensembleInferenceSeconds == 3.5);
        CHECK (loaded->ensembleBlendSeconds >= 0.0);
        CHECK (nearlyEqual (static_cast<float> (loaded->elapsedSeconds), static_cast<float> (3.5 + loaded->ensembleBlendSeconds)));
        CHECK (loaded->stems.size() == 4);
        CHECK (! loaded->hasUsableEnsembleParts());
        for (int i = 0; i < 4; ++i)
        {
            const auto part = jobDir.getChildFile ("parts").getChildFile (i == 0 ? "htdemucs-4" : "scnet-small");
            CHECK (part.createDirectory());
            CHECK (part.getChildFile ("manifest.json").replaceWithText ("{}"));
        }
        CHECK (loaded->hasUsableEnsembleParts());
        for (const auto& stem : loaded->stems)
        {
            const auto* originalA = a->findStem (stem.id);
            const auto* originalB = b->findStem (stem.id);
            for (int channel = 0; channel < 2; ++channel)
                for (int frame = 0; frame < 48; ++frame)
                    CHECK (nearlyEqual (stem.audio.getSample (channel, frame),
                                        0.4f * originalA->audio.getSample (channel, frame)
                                            + 0.6f * originalB->audio.getSample (channel, frame)));
        }
    }
    jobDir.deleteRecursively();
}

/** SR-08: stem loading is bounded and abort-aware (J2/J3). A 40000-frame clip
    crosses multiple 16384-frame decode chunks; aborting must stop promptly
    without decoding the remaining stems.
*/
void testChunkedLoadingAndAbort()
{
    constexpr int frames = 40000;
    auto a = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, frames);
    auto b = makeCache ("scnet-small", "SCNet Small", { "vocals", "drums", "bass", "other" }, frames);
    const auto jobDir = juce::File::getSpecialLocation (juce::File::tempDirectory)
                            .getChildFile ("stemline-ensemble-load-test-" + juce::Uuid().toString());
    CHECK (jobDir.createDirectory());
    juce::String error;
    std::shared_ptr<RenderCache> written;
    CHECK (writeEnsembleResult (*a, *b, 0.3f, jobDir, 2.25, error, &written));
    CHECK (error.isEmpty());
    CHECK (written != nullptr);
    if (written == nullptr)
    {
        jobDir.deleteRecursively();
        return;
    }

    const auto stemsDir = jobDir.getChildFile ("stems");
    const auto manifestFile = jobDir.getChildFile ("manifest.json");
    // Fresh jobs keep the fixed stems/<id>.wav layout; cacheOut already carries
    // the matching absolute sourceFile paths without any reload.
    CHECK (relativeFileList (stemsDir).size() == 4);
    CHECK (versionedStemNames (stemsDir).isEmpty());
    CHECK (tempManifestNames (jobDir).isEmpty());
    CHECK (manifestFile.existsAsFile());
    checkCacheOutMetadata (*written, jobDir, 0.3f, 2.25, frames);
    const auto fixedManifestFiles = manifestStemFiles (manifestFile);
    CHECK (fixedManifestFiles.size() == 4);
    if (fixedManifestFiles.size() == 4)
        for (int index = 0; index < 4; ++index)
            CHECK (fixedManifestFiles[index] == "stems/" + juce::String (written->stems[static_cast<size_t> (index)].id) + ".wav");

    // The chunked writer must preserve samples across every chunk boundary,
    // and cacheOut's peaks/audio must match an independent weighted sum.
    const int boundaryFrames[] { 0, 1, 16383, 16384, 16385, 32767, 32768, 39999 };
    for (const auto& stem : written->stems)
    {
        const auto fixedFile = stemsDir.getChildFile (stem.id + ".wav");
        CHECK (stem.sourceFile == fixedFile);
        CHECK (stem.sourceFile.existsAsFile());
        CHECK (juce::File::isAbsolutePath (stem.sourceFile.getFullPathName()));
        const auto* sourceA = a->findStem (stem.id);
        const auto* sourceB = b->findStem (stem.id);
        CHECK (sourceA != nullptr && sourceB != nullptr);
        if (sourceA == nullptr || sourceB == nullptr)
            continue;
        auto expectedPeak = 0.0f;
        for (int channel = 0; channel < 2; ++channel)
        {
            for (const int frame : boundaryFrames)
                CHECK (nearRelative (stem.audio.getSample (channel, frame),
                                     0.7f * sourceA->audio.getSample (channel, frame)
                                         + 0.3f * sourceB->audio.getSample (channel, frame)));
            for (int frame = 0; frame < frames; ++frame)
                expectedPeak = juce::jmax (expectedPeak,
                                           std::abs (0.7f * sourceA->audio.getSample (channel, frame)
                                                     + 0.3f * sourceB->audio.getSample (channel, frame)));
        }
        CHECK (nearRelative (stem.peak, expectedPeak, 1.0e-4f));
    }

    // Default two-argument call still loads, and the chunked decode reproduces
    // the in-memory blend exactly.
    error.clear();
    auto loaded = RenderCache::loadFromJobDirectory (jobDir, error);
    CHECK (loaded != nullptr);
    CHECK (error.isEmpty());
    if (loaded != nullptr)
    {
        checkLoadedMatchesCacheOut (*written, *loaded);
        CHECK (loaded->stems.size() == 4);
        for (const auto& stem : loaded->stems)
            CHECK (stem.sourceFile == stemsDir.getChildFile (stem.id + ".wav"));
    }

    // Never-abort callback: every stem is decoded in more than one chunk, so
    // the poll count is higher than one pre-stem poll per stem.
    int calls = 0;
    error.clear();
    auto polled = RenderCache::loadFromJobDirectory (jobDir, error, [&calls]
    {
        ++calls;
        return false;
    });
    CHECK (polled != nullptr);
    CHECK (error.isEmpty());
    CHECK (calls > 1 + 4 * 2);

    // Abort before the second chunk of the first stem (call 4: start, stem
    // pre-check, chunk 1, chunk 2). No later stem or chunk is polled/decoded.
    calls = 0;
    error.clear();
    auto cancelled = RenderCache::loadFromJobDirectory (jobDir, error, [&calls] { return ++calls >= 4; });
    CHECK (cancelled == nullptr);
    CHECK (error == "Loading stems was cancelled.");
    CHECK (calls == 4);

    // Abort between stems: call 6 is the second stem's pre-check after all
    // three chunks of the first stem were decoded.
    calls = 0;
    error.clear();
    cancelled = RenderCache::loadFromJobDirectory (jobDir, error, [&calls] { return ++calls >= 6; });
    CHECK (cancelled == nullptr);
    CHECK (error == "Loading stems was cancelled.");
    CHECK (calls == 6);

    // Immediate abort: only the initial poll happens and no manifest/WAV read.
    calls = 0;
    error.clear();
    cancelled = RenderCache::loadFromJobDirectory (jobDir, error, [&calls]
    {
        ++calls;
        return true;
    });
    CHECK (cancelled == nullptr);
    CHECK (error == "Loading stems was cancelled.");
    CHECK (calls == 1);

    // Aborted loads leave no bad state behind: a normal load still succeeds.
    error.clear();
    auto afterAborts = RenderCache::loadFromJobDirectory (jobDir, error);
    CHECK (afterAborts != nullptr);
    CHECK (error.isEmpty());
    jobDir.deleteRecursively();
}

/** SR-08 / J1: re-blend publishes a new generation atomically. A veto at
    beforeCommit or any shouldAbort leaves the old manifest and old fixed
    stems byte-for-byte intact, with no versioned stems or temp manifest left
    behind. A successful re-blend writes versioned stems, atomically swaps the
    manifest, returns a fully populated cacheOut and keeps the old stems.
*/
void testAtomicVersionedReblend()
{
    auto a = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, 48);
    auto b = makeCache ("scnet-small", "SCNet Small", { "vocals", "drums", "bass", "other" }, 48);
    const auto jobDir = juce::File::getSpecialLocation (juce::File::tempDirectory)
                            .getChildFile ("stemline-ensemble-reblend-test-" + juce::Uuid().toString());
    CHECK (jobDir.createDirectory());
    const auto stemsDir = jobDir.getChildFile ("stems");
    const auto manifestFile = jobDir.getChildFile ("manifest.json");
    juce::String error;

    std::shared_ptr<RenderCache> firstCache;
    CHECK (writeEnsembleResult (*a, *b, 0.60f, jobDir, 3.5, error, &firstCache));
    CHECK (error.isEmpty());
    CHECK (firstCache != nullptr);
    if (firstCache == nullptr)
    {
        jobDir.deleteRecursively();
        return;
    }
    checkCacheOutMetadata (*firstCache, jobDir, 0.60f, 3.5, 48);

    const auto baselineSnapshot = snapshotFiles (jobDir);
    const auto baselineManifest = readFileBytes (manifestFile);
    const auto baselineFiles = relativeFileList (jobDir);
    const auto fixedStems = fixedStemSnapshot (jobDir);
    CHECK (baselineManifest.getSize() > 0);
    CHECK (baselineFiles.size() == 5);
    CHECK (fixedStems.size() == 4);
    CHECK (versionedStemNames (stemsDir).isEmpty());
    CHECK (tempManifestNames (jobDir).isEmpty());
    {
        error.clear();
        auto loaded = RenderCache::loadFromJobDirectory (jobDir, error);
        CHECK (loaded != nullptr);
        if (loaded != nullptr)
        {
            CHECK (nearlyEqual (loaded->ensembleMix, 0.60f));
            CHECK (loaded->stems.size() == 4);
            for (const auto& stem : loaded->stems)
                CHECK (stem.sourceFile == stemsDir.getChildFile (stem.id + ".wav"));
        }
    }

    // (1) beforeCommit veto: every new stem and the temp manifest already
    // exist, while old manifest + old stems are still intact and loadable.
    // Returning false must remove only the new generation.
    bool beforeCommitCalled = false;
    bool newStemsPresentAtCommit = false;
    bool tempManifestPresentAtCommit = false;
    bool oldGenerationIntactAtCommit = false;
    bool oldGenerationLoadableAtCommit = false;
    std::shared_ptr<RenderCache> rejected;
    error.clear();
    CHECK (! writeEnsembleResult (*a, *b, 0.25f, jobDir, 3.5, error, &rejected,
                                  {},
                                  [&]
                                  {
                                      beforeCommitCalled = true;
                                      const auto newNames = versionedStemNames (stemsDir);
                                      newStemsPresentAtCommit = newNames.size() == 4;
                                      for (const auto& name : newNames)
                                          newStemsPresentAtCommit = newStemsPresentAtCommit
                                                                    && stemsDir.getChildFile (name).existsAsFile()
                                                                    && stemsDir.getChildFile (name).isAChildOf (jobDir);
                                      const auto tempNames = tempManifestNames (jobDir);
                                      tempManifestPresentAtCommit = tempNames.size() == 1
                                                                    && jobDir.getChildFile (tempNames[0]).getSize() > 0;
                                      oldGenerationIntactAtCommit = readFileBytes (manifestFile) == baselineManifest
                                                                    && fixedStemsUnchanged (fixedStems, jobDir);
                                      juce::String callbackError;
                                      const auto during = RenderCache::loadFromJobDirectory (jobDir, callbackError);
                                      oldGenerationLoadableAtCommit = during != nullptr
                                                                      && callbackError.isEmpty()
                                                                      && nearlyEqual (during->ensembleMix, 0.60f);
                                      return false;
                                  }));
    CHECK (beforeCommitCalled);
    CHECK (newStemsPresentAtCommit);
    CHECK (tempManifestPresentAtCommit);
    CHECK (oldGenerationIntactAtCommit);
    CHECK (oldGenerationLoadableAtCommit);
    CHECK (error == "Cancelled");
    CHECK (rejected == nullptr);
    CHECK (snapshotMatches (baselineSnapshot, jobDir));
    CHECK (relativeFileList (jobDir) == baselineFiles);
    CHECK (versionedStemNames (stemsDir).isEmpty());
    CHECK (tempManifestNames (jobDir).isEmpty());
    CHECK (readFileBytes (manifestFile) == baselineManifest);
    CHECK (fixedStemsUnchanged (fixedStems, jobDir));
    {
        error.clear();
        auto loaded = RenderCache::loadFromJobDirectory (jobDir, error);
        CHECK (loaded != nullptr);
        if (loaded != nullptr)
        {
            CHECK (nearlyEqual (loaded->ensembleMix, 0.60f));
            CHECK (loaded->stems.size() == 4);
            for (const auto& stem : loaded->stems)
            {
                const auto* sourceA = a->findStem (stem.id);
                const auto* sourceB = b->findStem (stem.id);
                CHECK (sourceA != nullptr && sourceB != nullptr);
                if (sourceA == nullptr || sourceB == nullptr)
                    continue;
                for (int channel = 0; channel < 2; ++channel)
                    for (int frame = 0; frame < 48; ++frame)
                        CHECK (nearRelative (stem.audio.getSample (channel, frame),
                                             0.4f * sourceA->audio.getSample (channel, frame)
                                                 + 0.6f * sourceB->audio.getSample (channel, frame)));
            }
        }
    }

    // (2) Immediate shouldAbort: write returns at once and touches nothing.
    int abortPolls = 0;
    rejected.reset();
    error.clear();
    CHECK (! writeEnsembleResult (*a, *b, 0.25f, jobDir, 3.5, error, &rejected,
                                  [&abortPolls]
                                  {
                                      ++abortPolls;
                                      return true;
                                  },
                                  {}));
    CHECK (abortPolls == 1);
    CHECK (error == "Cancelled");
    CHECK (rejected == nullptr);
    CHECK (snapshotMatches (baselineSnapshot, jobDir));
    CHECK (versionedStemNames (stemsDir).isEmpty());
    CHECK (tempManifestNames (jobDir).isEmpty());

    // (3) Abort as soon as the first new stem file appears (inside the chunked
    // WAV writer): the partial new stem is deleted, old generation untouched.
    abortPolls = 0;
    bool vetoCalledAfterAbort = false;
    rejected.reset();
    error.clear();
    CHECK (! writeEnsembleResult (*a, *b, 0.25f, jobDir, 3.5, error, &rejected,
                                  [&]
                                  {
                                      ++abortPolls;
                                      return ! versionedStemNames (stemsDir).isEmpty();
                                  },
                                  [&]
                                  {
                                      vetoCalledAfterAbort = true;
                                      return true;
                                  }));
    CHECK (abortPolls > 0);
    CHECK (! vetoCalledAfterAbort);
    CHECK (error == "Cancelled");
    CHECK (rejected == nullptr);
    CHECK (snapshotMatches (baselineSnapshot, jobDir));
    CHECK (versionedStemNames (stemsDir).isEmpty());
    CHECK (tempManifestNames (jobDir).isEmpty());

    // (4) Abort after one complete new stem was written: the check between
    // stems removes that new stem; old generation untouched.
    abortPolls = 0;
    vetoCalledAfterAbort = false;
    rejected.reset();
    error.clear();
    CHECK (! writeEnsembleResult (*a, *b, 0.25f, jobDir, 3.5, error, &rejected,
                                  [&]
                                  {
                                      ++abortPolls;
                                      for (const auto& name : versionedStemNames (stemsDir))
                                          if (stemsDir.getChildFile (name).getSize() > 128)
                                              return true;
                                      return false;
                                  },
                                  [&]
                                  {
                                      vetoCalledAfterAbort = true;
                                      return true;
                                  }));
    CHECK (abortPolls > 0);
    CHECK (! vetoCalledAfterAbort);
    CHECK (error == "Cancelled");
    CHECK (rejected == nullptr);
    CHECK (snapshotMatches (baselineSnapshot, jobDir));
    CHECK (versionedStemNames (stemsDir).isEmpty());
    CHECK (tempManifestNames (jobDir).isEmpty());

    // (5) Abort once the temp manifest exists (before commit): all four new
    // stems and the temp manifest are removed; beforeCommit is never called.
    abortPolls = 0;
    vetoCalledAfterAbort = false;
    rejected.reset();
    error.clear();
    CHECK (! writeEnsembleResult (*a, *b, 0.25f, jobDir, 3.5, error, &rejected,
                                  [&]
                                  {
                                      ++abortPolls;
                                      return ! tempManifestNames (jobDir).isEmpty();
                                  },
                                  [&]
                                  {
                                      vetoCalledAfterAbort = true;
                                      return true;
                                  }));
    CHECK (abortPolls > 0);
    CHECK (! vetoCalledAfterAbort);
    CHECK (error == "Cancelled");
    CHECK (rejected == nullptr);
    CHECK (snapshotMatches (baselineSnapshot, jobDir));
    CHECK (versionedStemNames (stemsDir).isEmpty());
    CHECK (tempManifestNames (jobDir).isEmpty());

    // (6) Successful re-blend at 0.25: versioned stems, atomic manifest swap,
    // fully populated cacheOut, matching reload, old stems still present.
    std::shared_ptr<RenderCache> reblended;
    error.clear();
    CHECK (writeEnsembleResult (*a, *b, 0.25f, jobDir, 3.5, error, &reblended));
    CHECK (error.isEmpty());
    CHECK (reblended != nullptr);
    if (reblended == nullptr)
    {
        jobDir.deleteRecursively();
        return;
    }
    checkCacheOutMetadata (*reblended, jobDir, 0.25f, 3.5, 48);

    const auto newVersioned = versionedStemNames (stemsDir);
    CHECK (newVersioned.size() == 4);
    CHECK (tempManifestNames (jobDir).isEmpty());
    CHECK (relativeFileList (stemsDir).size() == 8);
    const auto newManifestBytes = readFileBytes (manifestFile);
    CHECK (! (newManifestBytes == baselineManifest));
    const auto newManifestFiles = manifestStemFiles (manifestFile);
    CHECK (newManifestFiles.size() == 4);
    juce::String generationToken;
    for (const auto& stem : reblended->stems)
    {
        const auto fileName = stem.sourceFile.getFileName();
        CHECK (juce::File::isAbsolutePath (stem.sourceFile.getFullPathName()));
        CHECK (stem.sourceFile.existsAsFile());
        CHECK (stem.sourceFile.getParentDirectory() == stemsDir);
        CHECK (fileName.startsWith (stem.id + "."));
        CHECK (fileName.endsWithIgnoreCase (".wav"));
        CHECK (fileName != stem.id + ".wav");
        const auto tokenForStem = fileName.substring (stem.id.length() + 1, fileName.length() - 4);
        CHECK (tokenForStem.isNotEmpty());
        if (generationToken.isEmpty())
            generationToken = tokenForStem;
        else
            CHECK (tokenForStem == generationToken);
        const auto expectedName = stem.id + "." + generationToken + ".wav";
        const auto expectedRelative = "stems/" + expectedName;
        CHECK (newVersioned.contains (expectedName));
        CHECK (newManifestFiles.contains (expectedRelative));

        const auto* sourceA = a->findStem (stem.id);
        const auto* sourceB = b->findStem (stem.id);
        CHECK (sourceA != nullptr && sourceB != nullptr);
        if (sourceA == nullptr || sourceB == nullptr)
            continue;
        CHECK (stem.label == displayStemName (stem.id));
        CHECK (stem.mixIndex == canonicalStemIndex (stem.id));
        CHECK (stem.audio.getNumChannels() == 2);
        CHECK (stem.audio.getNumSamples() == 48);
        auto expectedPeak = 0.0f;
        for (int channel = 0; channel < 2; ++channel)
        {
            for (int frame = 0; frame < 48; ++frame)
            {
                const auto expected = 0.75f * sourceA->audio.getSample (channel, frame)
                                    + 0.25f * sourceB->audio.getSample (channel, frame);
                expectedPeak = juce::jmax (expectedPeak, std::abs (expected));
                CHECK (nearRelative (stem.audio.getSample (channel, frame), expected));
            }
        }
        CHECK (nearRelative (stem.peak, expectedPeak));
    }
    CHECK (generationToken.isNotEmpty());
    {
        juce::StringArray expectedFiles (baselineFiles);
        for (const auto& name : newVersioned)
            expectedFiles.add ("stems/" + name);
        expectedFiles.sort (false);
        CHECK (relativeFileList (jobDir) == expectedFiles);
    }
    // Old manifest bytes are gone from manifest.json, but every old stem file
    // is still present and byte-for-byte unchanged.
    CHECK (fixedStemsUnchanged (fixedStems, jobDir));
    for (const auto& oldFile : baselineSnapshot)
        if (oldFile.first != "manifest.json")
            CHECK (readFileBytes (jobDir.getChildFile (oldFile.first)) == oldFile.second);

    error.clear();
    auto loaded = RenderCache::loadFromJobDirectory (jobDir, error);
    CHECK (loaded != nullptr);
    CHECK (error.isEmpty());
    if (loaded != nullptr)
    {
        checkLoadedMatchesCacheOut (*reblended, *loaded);
        CHECK (nearlyEqual (loaded->ensembleMix, 0.25f));
        for (const auto& stem : loaded->stems)
        {
            CHECK (stem.sourceFile == stemsDir.getChildFile (stem.id + "." + generationToken + ".wav"));
            CHECK (stem.audio.getNumSamples() == 48);
        }
    }

    // (7) A second re-blend over the versioned generation must not overwrite
    // the 0.25 stems either: it allocates a fresh token and keeps them intact.
    const auto firstReblendVersioned = newVersioned;
    FileSnapshot firstReblendStemBytes;
    for (const auto& name : firstReblendVersioned)
        firstReblendStemBytes.emplace_back ("stems/" + name, readFileBytes (stemsDir.getChildFile (name)));
    const auto firstReblendManifest = readFileBytes (manifestFile);
    std::shared_ptr<RenderCache> reblendedAgain;
    error.clear();
    CHECK (writeEnsembleResult (*a, *b, 0.8f, jobDir, 3.5, error, &reblendedAgain));
    CHECK (error.isEmpty());
    CHECK (reblendedAgain != nullptr);
    if (reblendedAgain != nullptr)
    {
        checkCacheOutMetadata (*reblendedAgain, jobDir, 0.8f, 3.5, 48);
        const auto secondVersioned = versionedStemNames (stemsDir);
        CHECK (secondVersioned.size() == 8);
        CHECK (relativeFileList (stemsDir).size() == 12);
        CHECK (tempManifestNames (jobDir).isEmpty());
        CHECK (! (readFileBytes (manifestFile) == firstReblendManifest));
        for (const auto& oldVersioned : firstReblendVersioned)
            CHECK (secondVersioned.contains (oldVersioned));
        for (const auto& oldFile : firstReblendStemBytes)
            CHECK (readFileBytes (jobDir.getChildFile (oldFile.first)) == oldFile.second);
        for (const auto& stem : reblendedAgain->stems)
        {
            CHECK (! firstReblendVersioned.contains (stem.sourceFile.getFileName()));
            CHECK (stem.sourceFile.existsAsFile());
        }
        error.clear();
        auto loadedAgain = RenderCache::loadFromJobDirectory (jobDir, error);
        CHECK (loadedAgain != nullptr);
        if (loadedAgain != nullptr)
        {
            CHECK (nearlyEqual (loadedAgain->ensembleMix, 0.8f));
            checkLoadedMatchesCacheOut (*reblendedAgain, *loadedAgain);
        }
    }
    jobDir.deleteRecursively();
}

/** SR-08: if the atomic manifest rename cannot be completed, every newly
    written stem and the temp manifest are cleaned up and the call fails.
*/
void testCommitFailureCleansUpNewGeneration()
{
    auto a = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, 32);
    auto b = makeCache ("scnet-small", "SCNet Small", { "vocals", "drums", "bass", "other" }, 32);
    const auto jobDir = juce::File::getSpecialLocation (juce::File::tempDirectory)
                            .getChildFile ("stemline-ensemble-commit-fail-test-" + juce::Uuid().toString());
    CHECK (jobDir.createDirectory());
    // A directory at the manifest path makes the atomic rename fail.
    const auto manifestPath = jobDir.getChildFile ("manifest.json");
    CHECK (manifestPath.createDirectory());
    juce::String error;
    std::shared_ptr<RenderCache> outcome;
    CHECK (! writeEnsembleResult (*a, *b, 0.5f, jobDir, 1.0, error, &outcome));
    CHECK (error.isNotEmpty());
    CHECK (error.containsIgnoreCase ("manifest"));
    CHECK (outcome == nullptr);
    CHECK (manifestPath.isDirectory());
    CHECK (tempManifestNames (jobDir).isEmpty());
    CHECK (relativeFileList (jobDir.getChildFile ("stems")).isEmpty());
    jobDir.deleteRecursively();
}

void testSessionEnsembleSettingsAndPersistence()
{
    CHECK (clampEnsembleMix (-1.0f) == 0.0f);
    CHECK (clampEnsembleMix (2.0f) == 1.0f);
    CHECK (clampEnsembleMix (std::numeric_limits<float>::quiet_NaN()) == 0.5f);
    CHECK (formatEnsembleSplit (0.25f) == "A 75%  /  B 25%");

    Session session;
    session.initialise();
    CHECK (! session.isEnsembleSelected());
    const auto defaults = session.getEnsembleSettings();
    CHECK (defaults.modelAId == "htdemucs-4");
    CHECK (defaults.modelBId == "scnet-small");
    CHECK (nearlyEqual (defaults.mixAmount, 0.5f));
    CHECK (ModelCatalog::ensembleModels().size() == 3);
    CHECK (! ModelCatalog::isEnsembleEligible (*ModelCatalog::find ("bs-roformer-vocals")));
    CHECK (ModelCatalog::isEnsembleEligible (*ModelCatalog::find ("bs-roformer-4")));
    CHECK (! ModelCatalog::isEnsembleEligible (*ModelCatalog::find ("mdx23c-drumsep")));
    CHECK (ModelCatalog::groups().size() == 4);
    const std::vector<juce::String> expectedGroupNames { "4-stem", "Vocals", "Drums", "Utils" };
    for (size_t i = 0; i < ModelCatalog::groups().size() && i < expectedGroupNames.size(); ++i)
        CHECK (ModelCatalog::groups()[i].name == expectedGroupNames[i]);
    CHECK (ModelCatalog::modelsInGroup ("4-stem").size() == 3);
    CHECK (ModelCatalog::modelsInGroup ("vocals").size() == 1);
    CHECK (ModelCatalog::modelsInGroup ("drums").size() == 1);
    CHECK (ModelCatalog::modelsInGroup ("utils").size() == 2);
    CHECK (ModelCatalog::groupSupportsEnsemble ("4-stem"));
    CHECK (! ModelCatalog::groupSupportsEnsemble ("vocals"));
    CHECK (! ModelCatalog::groupSupportsEnsemble ("drums"));
    CHECK (! ModelCatalog::groupSupportsEnsemble ("utils"));
    CHECK (ModelCatalog::ensembleModelsInGroup ("4-stem").size() == 3);
    CHECK (ModelCatalog::ensembleModelsInGroup ("vocals").empty());
    CHECK (ModelCatalog::ensembleModelsInGroup ("drums").empty());
    CHECK (ModelCatalog::ensembleModelsInGroup ("utils").empty());
    CHECK (ModelCatalog::find ("bs-roformer-vocals")->groupId == "vocals");
    CHECK (ModelCatalog::find ("mdx23c-drumsep")->groupId == "drums");
    CHECK (ModelCatalog::find ("melband-denoise")->groupId == "utils");
    CHECK (! Session::isValidEnsembleSettings ({ "bs-roformer-vocals", "bs-roformer-4", 0.5f }));
    CHECK (! Session::isValidEnsembleSettings ({ "melband-dereverb", "melband-denoise", 0.5f }));
    for (const auto* id : { "kick", "snare", "toms", "hh", "ride", "crash" })
        CHECK (canonicalStemIndex (id) >= 0);

    session.setEnsembleSelected (true);
    CHECK (session.isEnsembleSelected());
    session.setEnsembleMix (0.8f);
    CHECK (nearlyEqual (session.getEnsembleSettings().mixAmount, 0.8f));
    session.setEnsembleMix (4.0f);
    CHECK (nearlyEqual (session.getEnsembleSettings().mixAmount, 1.0f));
    session.setEnsembleMix (0.8f);

    // Invalid pairs are ignored, leaving the previous configuration untouched.
    auto invalid = session.getEnsembleSettings();
    invalid.modelAId = "bs-roformer-vocals";
    session.setEnsembleSettings (invalid);
    CHECK (session.getEnsembleSettings().modelAId == "htdemucs-4");
    invalid = session.getEnsembleSettings();
    invalid.modelBId = invalid.modelAId;
    session.setEnsembleSettings (invalid);
    CHECK (session.getEnsembleSettings().modelBId == "scnet-small");
    invalid = session.getEnsembleSettings();
    invalid.modelBId = "bs-roformer-vocals";
    session.setEnsembleSettings (invalid);
    CHECK (session.getEnsembleSettings().modelBId == "scnet-small");

    // Slots may be swapped while staying distinct.
    EnsembleSettings swapped { "scnet-small", "htdemucs-4", 0.3f };
    CHECK (Session::isValidEnsembleSettings (swapped));
    session.setEnsembleSettings (swapped);
    const auto json = session.serialiseState();

    Session restored;
    restored.initialise();
    CHECK (restored.applySerialisedState (json));
    CHECK (restored.isEnsembleSelected());
    const auto persisted = restored.getEnsembleSettings();
    CHECK (persisted.modelAId == "scnet-small");
    CHECK (persisted.modelBId == "htdemucs-4");
    CHECK (nearlyEqual (persisted.mixAmount, 0.3f));
}

void testEnsembleStateAppliedIdentity()
{
    EnsembleFixture fixture (0.26f);
    const auto state = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.26f));
    CHECK (state.ensembleMode);
    CHECK (state.hasLoadedResult);
    CHECK (state.loadedIsEnsemble);
    CHECK (state.loadedModelName == "Ensemble (HTDemucs 4 + SCNet Small)");
    CHECK (state.loadedModelAId == "htdemucs-4");
    CHECK (state.loadedModelBId == "scnet-small");
    CHECK (state.loadedModelAName == "HTDemucs 4");
    CHECK (state.loadedModelBName == "SCNet Small");
    CHECK (nearlyEqual (state.loadedMix, 0.26f));
    CHECK (nearlyEqual (state.targetMix, 0.26f));
    CHECK (state.samePair);
    CHECK (state.targetApplied);
    CHECK (! state.pending);
    CHECK (state.partsUsable);
    CHECK (! state.reblendNeeded);
    CHECK (! state.reblendPossible);
    CHECK (! state.reblendFailed);
    CHECK (! state.canApplyMix);
    CHECK (! state.autoReblendEligible);
    CHECK (! state.separateRequired);

    // Within tolerance the loaded blend already counts as the target split.
    const auto withinTolerance = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.26f + 0.0004f));
    CHECK (withinTolerance.targetApplied);
    CHECK (! withinTolerance.pending);
    CHECK (! withinTolerance.autoReblendEligible);
    CHECK (! withinTolerance.separateRequired);

    // Just outside tolerance the target is pending and auto re-blend eligible;
    // the applied mix reported by the state stays at the loaded value.
    const auto beyondTolerance = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.26f + 0.0006f));
    CHECK (! beyondTolerance.targetApplied);
    CHECK (beyondTolerance.pending);
    CHECK (beyondTolerance.reblendNeeded);
    CHECK (beyondTolerance.canApplyMix);
    CHECK (beyondTolerance.autoReblendEligible);
    CHECK (nearlyEqual (beyondTolerance.loadedMix, 0.26f));
    CHECK (nearlyEqual (beyondTolerance.targetMix, 0.2606f));
}

void testEnsembleStateMixChangeAndAutoReblend()
{
    EnsembleFixture fixture (0.26f);
    const auto changed = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.43f));
    CHECK (changed.samePair);
    CHECK (! changed.targetApplied);
    CHECK (changed.pending);
    CHECK (changed.partsUsable);
    CHECK (changed.reblendNeeded);
    CHECK (changed.reblendPossible);
    CHECK (changed.canApplyMix);
    CHECK (changed.autoReblendEligible);
    CHECK (! changed.reblendFailed);
    CHECK (! changed.separateRequired);
    // The applied identity must not follow the target slider.
    CHECK (nearlyEqual (changed.loadedMix, 0.26f));
    CHECK (nearlyEqual (changed.targetMix, 0.43f));

    // While a job runs, auto re-blend is not eligible but the target is still
    // pending and a manual mix apply remains conceptually possible.
    const auto busy = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.43f, true));
    CHECK (busy.pending);
    CHECK (busy.canApplyMix);
    CHECK (! busy.autoReblendEligible);
    CHECK (! busy.separateRequired);

    // Without a backend a cached re-blend cannot run automatically.
    const auto noBackend = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.43f, false, false));
    CHECK (noBackend.pending);
    CHECK (noBackend.canApplyMix);
    CHECK (! noBackend.autoReblendEligible);

    // An attempt spent on a cancellation must not auto-loop; Apply mix remains.
    const auto cancelled = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.43f, false, true, true, false));
    CHECK (cancelled.pending);
    CHECK (cancelled.canApplyMix);
    CHECK (! cancelled.reblendFailed);
    CHECK (! cancelled.autoReblendEligible);
    CHECK (! cancelled.separateRequired);

    // Once the re-blend publishes the new blend, the state settles as applied.
    const auto applied = fixture.blendAt (0.43f);
    CHECK (applied != nullptr);
    const auto settled = evaluateEnsembleBlendState (
        makeBlendContext (applied.get(), "htdemucs-4", "scnet-small", 0.43f));
    CHECK (settled.targetApplied);
    CHECK (! settled.pending);
    CHECK (! settled.autoReblendEligible);
    CHECK (! settled.canApplyMix);
    CHECK (! settled.separateRequired);
    CHECK (nearlyEqual (settled.loadedMix, 0.43f));
}

void testEnsembleStatePairChangeNeedsSeparation()
{
    EnsembleFixture fixture (0.26f);
    const auto changed = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "bs-roformer-4", "scnet-small", 0.26f));
    CHECK (changed.hasLoadedResult);
    CHECK (changed.loadedIsEnsemble);
    // The loaded identity and applied split stay those of the cached result.
    CHECK (changed.loadedModelAId == "htdemucs-4");
    CHECK (changed.loadedModelBId == "scnet-small");
    CHECK (nearlyEqual (changed.loadedMix, 0.26f));
    CHECK (nearlyEqual (changed.targetMix, 0.26f));
    CHECK (! changed.samePair);
    CHECK (! changed.targetApplied);
    CHECK (changed.pending);
    CHECK (! changed.reblendNeeded);
    CHECK (! changed.reblendPossible);
    CHECK (! changed.canApplyMix);
    CHECK (! changed.autoReblendEligible);
    CHECK (changed.separateRequired);

    // Moving MIX while the pair is unmatched only changes the pending target;
    // it never makes the cached pair auto-reblend eligible.
    const auto moved = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "bs-roformer-4", "scnet-small", 0.57f));
    CHECK (! moved.samePair);
    CHECK (moved.pending);
    CHECK (moved.separateRequired);
    CHECK (! moved.autoReblendEligible);
    CHECK (nearlyEqual (moved.loadedMix, 0.26f));
    CHECK (nearlyEqual (moved.targetMix, 0.57f));

    // Swapping the slots changes the blend roles, so it is not the cached pair.
    const auto swapped = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "scnet-small", "htdemucs-4", 0.26f));
    CHECK (! swapped.samePair);
    CHECK (swapped.pending);
    CHECK (swapped.separateRequired);
    CHECK (! swapped.autoReblendEligible);

    // Even with the backend ready and idle, a pair change is never auto-applied.
    const auto busy = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "bs-roformer-4", "scnet-small", 0.57f, true));
    CHECK (busy.pending);
    CHECK (busy.separateRequired);
    CHECK (! busy.autoReblendEligible);
}

void testEnsembleStateReturnToCachedPair()
{
    EnsembleFixture fixture (0.26f);
    const auto away = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "bs-roformer-4", "scnet-small", 0.43f));
    CHECK (away.pending);
    CHECK (away.separateRequired);
    CHECK (! away.autoReblendEligible);

    // Returning A to the cached model makes the already-pending 43% target
    // immediately eligible for the normal automatic re-blend.
    const auto back = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.43f));
    CHECK (back.samePair);
    CHECK (! back.targetApplied);
    CHECK (back.pending);
    CHECK (back.partsUsable);
    CHECK (back.reblendNeeded);
    CHECK (back.canApplyMix);
    CHECK (back.autoReblendEligible);
    CHECK (! back.reblendFailed);
    CHECK (! back.separateRequired);
    CHECK (nearlyEqual (back.loadedMix, 0.26f));
    CHECK (nearlyEqual (back.targetMix, 0.43f));

    // Returning to the cached pair at the already-applied split needs nothing.
    const auto untouched = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.26f));
    CHECK (untouched.targetApplied);
    CHECK (! untouched.pending);
    CHECK (! untouched.autoReblendEligible);

    // After the automatic re-blend completes, the target is applied.
    const auto applied = fixture.blendAt (0.43f);
    CHECK (applied != nullptr);
    const auto settled = evaluateEnsembleBlendState (
        makeBlendContext (applied.get(), "htdemucs-4", "scnet-small", 0.43f));
    CHECK (settled.targetApplied);
    CHECK (! settled.pending);
    CHECK (! settled.autoReblendEligible);
    CHECK (nearlyEqual (settled.loadedMix, 0.43f));
}

void testEnsembleStateMissingParts()
{
    // No retained parts at all: a mix change stays pending but cannot re-blend.
    EnsembleFixture noParts (0.26f, false);
    CHECK (! noParts.loaded->hasUsableEnsembleParts());
    const auto missing = evaluateEnsembleBlendState (
        makeBlendContext (noParts.loaded.get(), "htdemucs-4", "scnet-small", 0.43f));
    CHECK (missing.samePair);
    CHECK (missing.pending);
    CHECK (! missing.partsUsable);
    CHECK (missing.reblendNeeded);
    CHECK (! missing.reblendPossible);
    CHECK (! missing.reblendFailed);
    CHECK (! missing.canApplyMix);
    CHECK (! missing.autoReblendEligible);
    CHECK (missing.separateRequired);
    CHECK (nearlyEqual (missing.loadedMix, 0.26f));

    // With the target already applied, deleted parts do not make it pending.
    const auto alreadyApplied = evaluateEnsembleBlendState (
        makeBlendContext (noParts.loaded.get(), "htdemucs-4", "scnet-small", 0.26f));
    CHECK (alreadyApplied.targetApplied);
    CHECK (! alreadyApplied.pending);
    CHECK (! alreadyApplied.autoReblendEligible);
    CHECK (! alreadyApplied.canApplyMix);
    CHECK (! alreadyApplied.separateRequired);

    // Only one of the two retained results is present: still not usable.
    EnsembleFixture onePart (0.26f, true, false);
    CHECK (! onePart.loaded->hasUsableEnsembleParts());
    const auto partial = evaluateEnsembleBlendState (
        makeBlendContext (onePart.loaded.get(), "htdemucs-4", "scnet-small", 0.43f));
    CHECK (partial.samePair);
    CHECK (partial.pending);
    CHECK (! partial.partsUsable);
    CHECK (! partial.canApplyMix);
    CHECK (! partial.autoReblendEligible);
    CHECK (partial.separateRequired);
}

void testEnsembleStateNonEnsembleCache()
{
    auto single = makeCache ("mdx23c-drumsep", "MDX23C DrumSep", { "kick", "snare", "toms", "hh", "ride", "crash" }, 32);
    const auto state = evaluateEnsembleBlendState (
        makeBlendContext (single.get(), "htdemucs-4", "scnet-small", 0.5f));
    CHECK (state.hasLoadedResult);
    CHECK (! state.loadedIsEnsemble);
    CHECK (state.loadedModelName == "MDX23C DrumSep");
    CHECK (state.loadedModelAId.isEmpty());
    CHECK (state.loadedModelBId.isEmpty());
    CHECK (nearlyEqual (state.targetMix, 0.5f));
    CHECK (! state.samePair);
    CHECK (! state.targetApplied);
    CHECK (state.pending);
    CHECK (! state.partsUsable);
    CHECK (! state.reblendNeeded);
    CHECK (! state.reblendPossible);
    CHECK (! state.canApplyMix);
    CHECK (! state.autoReblendEligible);
    CHECK (state.separateRequired);

    // A single-model cache whose model id matches target slot A is still not
    // an ensemble blend of the target pair.
    auto singleHt = makeCache ("htdemucs-4", "HTDemucs 4", { "vocals", "drums", "bass", "other" }, 32);
    const auto htState = evaluateEnsembleBlendState (
        makeBlendContext (singleHt.get(), "htdemucs-4", "scnet-small", 0.5f));
    CHECK (! htState.loadedIsEnsemble);
    CHECK (! htState.samePair);
    CHECK (htState.pending);
    CHECK (! htState.targetApplied);
    CHECK (! htState.autoReblendEligible);
    CHECK (htState.separateRequired);
}

void testEnsembleStateFailureAndRetrySemantics()
{
    EnsembleFixture fixture (0.26f);

    // A failed re-blend leaves the target pending, suppresses automatic retry
    // loops, and routes recovery to a full separation rather than repeating
    // the same local re-blend.
    const auto failed = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.43f, false, true, true, true));
    CHECK (failed.pending);
    CHECK (failed.samePair);
    CHECK (failed.reblendNeeded);
    CHECK (failed.reblendPossible);
    CHECK (failed.reblendFailed);
    CHECK (! failed.canApplyMix);
    CHECK (! failed.autoReblendEligible);
    CHECK (failed.separateRequired);
    CHECK (! failed.targetApplied);
    CHECK (nearlyEqual (failed.loadedMix, 0.26f));

    // Even if the caller did not mark the attempt as spent, a failed attempt
    // never auto-retries.
    const auto failedNotSpent = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.43f, false, true, false, true));
    CHECK (failedNotSpent.reblendFailed);
    CHECK (! failedNotSpent.autoReblendEligible);
    CHECK (! failedNotSpent.canApplyMix);
    CHECK (failedNotSpent.separateRequired);

    // Changing the target starts a fresh attempt policy: auto re-blend is
    // eligible again for the new mix.
    const auto newTarget = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.52f));
    CHECK (newTarget.pending);
    CHECK (! newTarget.reblendFailed);
    CHECK (newTarget.canApplyMix);
    CHECK (newTarget.autoReblendEligible);
    CHECK (! newTarget.separateRequired);
    CHECK (nearlyEqual (newTarget.targetMix, 0.52f));

    // A failure attributed to an older target is irrelevant once the target is
    // the already-applied one.
    const auto applied = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "htdemucs-4", "scnet-small", 0.26f, false, true, true, true));
    CHECK (applied.targetApplied);
    CHECK (! applied.pending);
    CHECK (! applied.reblendFailed);
    CHECK (! applied.autoReblendEligible);
    CHECK (! applied.separateRequired);

    // A failure recorded for the cached pair must not leak into a pair change
    // or claim that a local mix-only apply is available there.
    const auto pairChanged = evaluateEnsembleBlendState (
        makeBlendContext (fixture.loaded.get(), "bs-roformer-4", "scnet-small", 0.43f, false, true, true, true));
    CHECK (pairChanged.pending);
    CHECK (! pairChanged.samePair);
    CHECK (! pairChanged.reblendFailed);
    CHECK (! pairChanged.autoReblendEligible);
    CHECK (! pairChanged.canApplyMix);
    CHECK (pairChanged.separateRequired);

    // After a full recovery separation publishes the target blend, the state
    // is applied and no retry is pending.
    const auto recovered = fixture.blendAt (0.43f);
    CHECK (recovered != nullptr);
    const auto settled = evaluateEnsembleBlendState (
        makeBlendContext (recovered.get(), "htdemucs-4", "scnet-small", 0.43f));
    CHECK (settled.targetApplied);
    CHECK (! settled.pending);
    CHECK (! settled.reblendFailed);
    CHECK (! settled.autoReblendEligible);
    CHECK (! settled.separateRequired);
}

void testEnsembleStateIdleAndNoResult()
{
    EnsembleFixture fixture (0.26f);

    // Outside ensemble mode the identity is still reported, but no target is
    // applied, pending or eligible.
    EnsembleBlendContext idle;
    idle.ensembleSelected = false;
    idle.targetModelAId = "htdemucs-4";
    idle.targetModelBId = "scnet-small";
    idle.targetMix = 0.26f;
    idle.loadedResult = fixture.loaded.get();
    const auto idleState = evaluateEnsembleBlendState (idle);
    CHECK (! idleState.ensembleMode);
    CHECK (idleState.hasLoadedResult);
    CHECK (idleState.loadedIsEnsemble);
    CHECK (idleState.loadedModelName == "Ensemble (HTDemucs 4 + SCNet Small)");
    CHECK (! idleState.samePair);
    CHECK (! idleState.targetApplied);
    CHECK (! idleState.pending);
    CHECK (! idleState.canApplyMix);
    CHECK (! idleState.autoReblendEligible);
    CHECK (! idleState.separateRequired);

    // A fresh ensemble target with no loaded result is not "pending" (there is
    // no loaded result to misrepresent) but requires a separation.
    EnsembleBlendContext fresh;
    fresh.ensembleSelected = true;
    fresh.targetModelAId = "htdemucs-4";
    fresh.targetModelBId = "scnet-small";
    fresh.targetMix = 0.5f;
    fresh.loadedResult = nullptr;
    const auto freshState = evaluateEnsembleBlendState (fresh);
    CHECK (freshState.ensembleMode);
    CHECK (! freshState.hasLoadedResult);
    CHECK (! freshState.loadedIsEnsemble);
    CHECK (freshState.loadedModelName.isEmpty());
    CHECK (freshState.targetModelAId == "htdemucs-4");
    CHECK (freshState.targetModelBId == "scnet-small");
    CHECK (nearlyEqual (freshState.targetMix, 0.5f));
    CHECK (! freshState.targetApplied);
    CHECK (! freshState.pending);
    CHECK (! freshState.canApplyMix);
    CHECK (! freshState.autoReblendEligible);
    CHECK (freshState.separateRequired);

    // Target mix is clamped with the same rules as the mixer.
    EnsembleBlendContext clamped = fresh;
    clamped.targetMix = -2.0f;
    CHECK (evaluateEnsembleBlendState (clamped).targetMix == 0.0f);
    clamped.targetMix = 3.0f;
    CHECK (evaluateEnsembleBlendState (clamped).targetMix == 1.0f);
    clamped.targetMix = std::numeric_limits<float>::quiet_NaN();
    CHECK (evaluateEnsembleBlendState (clamped).targetMix == 0.5f);
    CHECK (evaluateEnsembleBlendState (clamped).loadedMix == 0.5f);
}
} // namespace

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInit;
    testWeightedAdditiveBlend();
    testNormalisedWeightsForMissingStems();
    testRejectsMismatchedResults();
    testWriteAndReloadEnsembleResult();
    testChunkedLoadingAndAbort();
    testAtomicVersionedReblend();
    testCommitFailureCleansUpNewGeneration();
    testSessionEnsembleSettingsAndPersistence();
    testEnsembleStateAppliedIdentity();
    testEnsembleStateMixChangeAndAutoReblend();
    testEnsembleStatePairChangeNeedsSeparation();
    testEnsembleStateReturnToCachedPair();
    testEnsembleStateMissingParts();
    testEnsembleStateNonEnsembleCache();
    testEnsembleStateFailureAndRetrySemantics();
    testEnsembleStateIdleAndNoResult();
    if (failures == 0)
        std::printf ("All ensemble engine tests passed.\n");
    else
        std::fprintf (stderr, "%d ensemble engine check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
