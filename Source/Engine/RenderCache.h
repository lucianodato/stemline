#pragma once

#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_core/juce_core.h>
#include <functional>
#include <memory>
#include <vector>

namespace stemline
{
/** One decoded output stem, ready for allocation-free playback. */
struct StemBuffer
{
    juce::String id;
    juce::String label;
    int mixIndex = -1;
    float peak = 0.0f;
    juce::AudioBuffer<float> audio;
    /** The cached WAV this stem was decoded from. Ensemble re-blends publish
        uniquely versioned stem files so a manifest swap can be atomic; export
        and drop paths follow this path rather than assuming stems/<id>.wav.
    */
    juce::File sourceFile;
};

/** Immutable result published to the ARA playback renderer. Buffers are stored
    at the render sample rate, so processBlock only copies and sums samples.
*/
struct RenderCache
{
    juce::String jobDir;
    juce::String manifestPath;
    juce::String modelId;
    juce::String modelName;
    juce::String architecture;
    juce::String device;
    double sampleRate = 44100.0;
    juce::int64 frameCount = 0;
    int numChannels = 2;
    double elapsedSeconds = 0.0;
    double sourceSampleRate = 44100.0;
    juce::int64 sourceFrameCount = 0;
    std::vector<StemBuffer> stems;

    /** Set when this cache is the additive blend of two model results. */
    bool isEnsemble = false;
    /** Applied share of model B (0 = A only, 1 = B only, 0.5 = equal). */
    float ensembleMix = 0.5f;
    juce::String ensembleModelAId;
    juce::String ensembleModelBId;
    juce::String ensembleModelAName;
    juce::String ensembleModelBName;
    /** Absolute paths of the retained per-model result folders used for fast
        mix-only re-blends. Empty for single-model caches.
    */
    juce::String ensemblePartDirA;
    juce::String ensemblePartDirB;
    double ensembleInferenceSeconds = 0.0;
    double ensembleBlendSeconds = 0.0;

    const StemBuffer* findStem (const juce::String& stemId) const noexcept;

    bool hasUsableEnsembleParts() const noexcept;

    /** Reads and validates the manifest and its float WAV files. Safe to call
        from a worker thread. Returns nullptr and fills error on failure.

        When shouldAbort is supplied it is polled before reading starts, before
        each stem and before every bounded decode chunk. If it returns true the
        load stops without decoding the remaining audio, sets error to a
        cancellation message and returns nullptr. The default preserves the
        non-cancellable behaviour of existing callers.
    */
    static std::shared_ptr<RenderCache> loadFromJobDirectory (const juce::File& jobDir,
                                                              juce::String& error,
                                                              const std::function<bool()>& shouldAbort = {});
};
} // namespace stemline
