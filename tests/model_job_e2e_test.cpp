// Opt-in end-to-end check for a single native model through Stemline's engine.
//
// Usage: stemline_model_e2e input.wav [modelId]
// Requires a Stemline data directory (STEMLINE_DATA_DIR) with the installed
// model and native runtime. Verifies helper selection, job completion, the
// published RenderCache, measured elapsed time and the final waveform overview
// for every single-model architecture (BS-RoFormer, SCNet, HTDemucs, MDX23C
// and the MelBand restoration backends).

#include "Engine/SeparationJob.h"
#include "Engine/Session.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_events/juce_events.h>

#include <cmath>
#include <cstdio>
#include <thread>

using namespace stemline;

namespace
{
bool waitForCompletion (const std::shared_ptr<Session>& session, JobStatus& status, double timeoutSeconds = 180.0)
{
    const auto start = juce::Time::getMillisecondCounterHiRes();
    for (;;)
    {
        status = session->getStatus();
        if (! status.isBusy())
            return true;
        if (juce::Time::getMillisecondCounterHiRes() - start > timeoutSeconds * 1000.0)
            return false;
        std::this_thread::sleep_for (std::chrono::milliseconds (50));
    }
}
} // namespace

int main (int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf (stderr, "usage: %s input.wav [modelId]\n", argv[0]);
        return 2;
    }
    juce::ScopedJuceInitialiser_GUI juceInit;
    const juce::File inputFile (argv[1]);
    const juce::String modelId = argc >= 3 ? argv[2] : "mdx23c-drumsep";
    const auto* info = ModelCatalog::find (modelId);
    if (info == nullptr)
    {
        std::fprintf (stderr, "Unknown model id: %s\n", modelId.toRawUTF8());
        return 2;
    }
    if (info->architecture != "mdx23c" && info->architecture != "mel_band_roformer"
        && info->architecture != "bs_roformer" && info->architecture != "scnet"
        && info->architecture != "htdemucs")
    {
        std::fprintf (stderr, "Expected a single-model catalog entry\n");
        return 2;
    }
    std::vector<juce::String> expected;
    if (info->architecture == "mdx23c")
        expected = { "kick", "snare", "toms", "hh", "ride", "crash" };
    else if (info->architecture == "htdemucs" || info->architecture == "scnet")
        // These helpers publish their training order (drums, bass, other, vocals).
        expected = { "drums", "bass", "other", "vocals" };
    else
        expected = info->stemIds;

    juce::WavAudioFormat wav;
    auto reader = std::unique_ptr<juce::AudioFormatReader> (
        wav.createReaderFor (inputFile.createInputStream().release(), true));
    if (reader == nullptr)
    {
        std::fprintf (stderr, "Cannot open %s\n", inputFile.getFullPathName().toRawUTF8());
        return 2;
    }
    ClipInfo clip;
    clip.valid = true;
    clip.sourceCount = 1;
    clip.name = inputFile.getFileNameWithoutExtension();
    clip.sampleRate = reader->sampleRate;
    clip.numChannels = static_cast<int> (reader->numChannels);
    clip.frameCount = reader->lengthInSamples;
    clip.durationSeconds = static_cast<double> (clip.frameCount) / clip.sampleRate;
    clip.renderSampleRate = 48000.0;
    const auto outputFrames = static_cast<juce::int64> (std::llround (
        static_cast<double> (reader->lengthInSamples) * clip.renderSampleRate / reader->sampleRate));

    auto session = std::make_shared<Session>();
    session->initialise();
    session->setClipInfo (clip);
    const auto jobId = juce::String ("e2e-") + info->id;
    session->beginJob (jobId, info->id, info->name, false);
    auto job = std::make_unique<SeparationJob> (session, std::move (reader), clip, jobId);
    job->launch();

    JobStatus status;
    if (! waitForCompletion (session, status) || status.phase != Phase::Complete)
    {
        std::fprintf (stderr, "Model job failed: %s\n%s\n", status.message.toRawUTF8(), status.errorDetail.toRawUTF8());
        return 1;
    }
    const auto cache = session->getRenderCache();
    if (cache == nullptr || cache->isEnsemble || cache->stems.size() != expected.size())
    {
        std::fprintf (stderr, "Published cache is missing or has the wrong number of stems\n");
        return 1;
    }
    std::printf ("Model job complete: %s / %s, %lld frames at %.0f Hz, %.2fs\n",
                 cache->modelName.toRawUTF8(), cache->architecture.toRawUTF8(),
                 static_cast<long long> (cache->frameCount), cache->sampleRate, cache->elapsedSeconds);
    std::printf ("Footer: %s\n", status.message.toRawUTF8());
    if (cache->modelId != info->id || cache->architecture != info->architecture || cache->device != "mlx-metal"
        || cache->frameCount != outputFrames || cache->sampleRate != 48000.0 || cache->numChannels != 2)
    {
        std::fprintf (stderr, "Unexpected cache metadata\n");
        return 1;
    }
    // Every native job path must persist a real positive, finite wall-clock
    // duration and surface it in the footer; unknown-time wording is covered
    // below with the same real job directory.
    if (! std::isfinite (cache->elapsedSeconds) || cache->elapsedSeconds <= 0.0)
    {
        std::fprintf (stderr, "Fresh job did not record a positive finite elapsedSeconds: %g\n", cache->elapsedSeconds);
        return 1;
    }
    if (! std::isfinite (status.elapsedSeconds) || status.elapsedSeconds <= 0.0
        || std::abs (status.elapsedSeconds - cache->elapsedSeconds) > 1.0e-9)
    {
        std::fprintf (stderr, "Job status elapsed time %.6fs does not match the manifest %.6fs\n",
                      status.elapsedSeconds, cache->elapsedSeconds);
        return 1;
    }
    const auto expectedFooter = "Stems ready  /  " + juce::String (cache->elapsedSeconds, 1) + "s on Metal";
    if (status.message != expectedFooter)
    {
        std::fprintf (stderr, "Fresh footer does not include the measured duration: expected '%s', got '%s'\n",
                      expectedFooter.toRawUTF8(), status.message.toRawUTF8());
        return 1;
    }
    if (status.environment.indexOf ("Metal") < 0)
    {
        std::fprintf (stderr, "Job did not report the Metal environment: %s\n", status.environment.toRawUTF8());
        return 1;
    }

    // A restored cache must keep the persisted duration in its footer.
    const auto savedState = session->serialiseState();
    {
        auto restored = std::make_shared<Session>();
        restored->initialise();
        if (! restored->applySerialisedState (savedState))
        {
            std::fprintf (stderr, "Restored session rejected the archived state\n");
            return 1;
        }
        const auto restoredCache = restored->getRenderCache();
        const auto restoredStatus = restored->getStatus();
        const auto restoredFooter = "Restored cached stems  /  " + juce::String (cache->elapsedSeconds, 1) + "s on Metal";
        if (restoredCache == nullptr || restoredCache->elapsedSeconds != cache->elapsedSeconds
            || restoredStatus.phase != Phase::Complete || restoredStatus.message != restoredFooter
            || restoredStatus.elapsedSeconds != cache->elapsedSeconds)
        {
            std::fprintf (stderr, "Restored cache did not keep the elapsed time in its footer: %s\n",
                          restoredStatus.message.toRawUTF8());
            return 1;
        }
    }

    // Old or unmeasured manifests (missing, zero or negative elapsedSeconds)
    // must omit the time suffix for both restored and freshly completed caches
    // instead of displaying a misleading "0.0s on Metal".
    const juce::File manifestFile (cache->manifestPath);
    const auto originalManifest = manifestFile.loadFileAsString();
    struct UnknownTimeCase
    {
        const char* label;
        bool present;
        double value;
        double expectedCacheSeconds;
    };
    const UnknownTimeCase unknownCases[] = {
        { "missing", false, 0.0, 0.0 },
        { "zero", true, 0.0, 0.0 },
        { "negative", true, -1.25, -1.25 },
    };
    for (const auto& c : unknownCases)
    {
        auto parsed = juce::JSON::parse (originalManifest);
        auto* object = parsed.getDynamicObject();
        if (object == nullptr)
        {
            std::fprintf (stderr, "Could not parse the job manifest for unknown-time checks\n");
            return 1;
        }
        if (c.present)
            object->setProperty ("elapsedSeconds", c.value);
        else
            object->removeProperty ("elapsedSeconds");
        if (! manifestFile.replaceWithText (juce::JSON::toString (parsed, true), false, false, "\n"))
        {
            std::fprintf (stderr, "Could not rewrite the job manifest for the %s elapsedSeconds check\n", c.label);
            return 1;
        }
        juce::String loadError;
        auto unknownCache = RenderCache::loadFromJobDirectory (juce::File (cache->jobDir), loadError);
        if (unknownCache == nullptr || unknownCache->elapsedSeconds != c.expectedCacheSeconds)
        {
            std::fprintf (stderr, "Manifest with %s elapsedSeconds did not load as unknown time: %s\n",
                          c.label, loadError.toRawUTF8());
            manifestFile.replaceWithText (originalManifest, false, false, "\n");
            return 1;
        }
        {
            auto restored = std::make_shared<Session>();
            restored->initialise();
            if (! restored->applySerialisedState (savedState))
            {
                std::fprintf (stderr, "Restored session rejected the archived state for %s elapsedSeconds\n", c.label);
                manifestFile.replaceWithText (originalManifest, false, false, "\n");
                return 1;
            }
            const auto restoredStatus = restored->getStatus();
            if (restoredStatus.phase != Phase::Complete || restoredStatus.message != "Restored cached stems"
                || restoredStatus.elapsedSeconds != 0.0 || restoredStatus.message.contains ("0.0s")
                || restoredStatus.message.contains ("on Metal"))
            {
                std::fprintf (stderr, "Restored %s elapsedSeconds footer is misleading: %s\n",
                              c.label, restoredStatus.message.toRawUTF8());
                manifestFile.replaceWithText (originalManifest, false, false, "\n");
                return 1;
            }
        }
        {
            Session completed;
            completed.initialise();
            completed.beginJob ("e2e-unknown-time", info->id, info->name, false);
            completed.completeJob ("e2e-unknown-time", unknownCache);
            const auto completedStatus = completed.getStatus();
            if (completedStatus.phase != Phase::Complete || completedStatus.message != "Stems ready"
                || completedStatus.elapsedSeconds != 0.0 || completedStatus.message.contains ("0.0s")
                || completedStatus.message.contains ("on Metal"))
            {
                std::fprintf (stderr, "Completed %s elapsedSeconds footer is misleading: %s\n",
                              c.label, completedStatus.message.toRawUTF8());
                manifestFile.replaceWithText (originalManifest, false, false, "\n");
                return 1;
            }
        }
    }
    if (! manifestFile.replaceWithText (originalManifest, false, false, "\n"))
    {
        std::fprintf (stderr, "Could not restore the job manifest after unknown-time checks\n");
        return 1;
    }

    for (size_t i = 0; i < cache->stems.size(); ++i)
    {
        const auto& stem = cache->stems[i];
        if (stem.id != expected[i] || stem.label.isEmpty() || stem.mixIndex != canonicalStemIndex (stem.id) || stem.mixIndex < 0
            || stem.audio.getNumSamples() != outputFrames || stem.audio.getNumChannels() != 2
            || ! std::isfinite (stem.peak) || stem.peak <= 0.0f)
        {
            std::fprintf (stderr, "Stem %s is missing, misordered or invalid\n", stem.id.toRawUTF8());
            return 1;
        }
        for (int channel = 0; channel < 2; ++channel)
            for (int frame = 0; frame < stem.audio.getNumSamples(); ++frame)
                if (! std::isfinite (stem.audio.getSample (channel, frame)))
                {
                    std::fprintf (stderr, "Stem %s contains a non-finite sample\n", stem.id.toRawUTF8());
                    return 1;
                }
        std::printf ("  %-6s %-6s peak %.6f\n", stem.id.toRawUTF8(), stem.label.toRawUTF8(), stem.peak);
    }
    const auto finalOverview = session->getFinalWaveform();
    if (finalOverview == nullptr || finalOverview->lanes.size() != expected.size() + 1
        || finalOverview->lanes.front().id != "mix")
    {
        std::fprintf (stderr, "Final waveform overview does not contain source plus all model stems\n");
        return 1;
    }
    for (const auto& id : expected)
        if (finalOverview->findLane (id) == nullptr)
        {
            std::fprintf (stderr, "Final waveform overview is missing %s\n", id.toRawUTF8());
            return 1;
        }
    std::printf ("All %s single-model engine checks passed.\n", info->architecture.toRawUTF8());
    return 0;
}
