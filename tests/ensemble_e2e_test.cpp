// Opt-in end-to-end check for the additive ensemble job.
//
// Usage: stemline_ensemble_e2e input.wav [modelA-id modelB-id]
// Requires a Stemline data directory (STEMLINE_DATA_DIR) with installed models
// and the native runtime. It renders the clip through both four-stem helpers,
// verifies the mixed stems sample-for-sample, then changes the mix and checks
// that the cached model results are re-blended without another model run.

#include "Engine/EnsembleMixer.h"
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

float maxBlendResidual (const RenderCache& blended,
                        const RenderCache& partA,
                        const RenderCache& partB,
                        float mix)
{
    auto worst = 0.0f;
    for (const auto& stem : blended.stems)
    {
        const auto* a = partA.findStem (stem.id);
        const auto* b = partB.findStem (stem.id);
        if (a == nullptr || b == nullptr)
            return 1.0e9f;
        for (int channel = 0; channel < stem.audio.getNumChannels(); ++channel)
        {
            for (int frame = 0; frame < stem.audio.getNumSamples(); ++frame)
            {
                const auto expected = (1.0f - mix) * a->audio.getSample (channel, frame)
                                    + mix * b->audio.getSample (channel, frame);
                worst = juce::jmax (worst, std::abs (stem.audio.getSample (channel, frame) - expected));
            }
        }
    }
    return worst;
}
} // namespace

int main (int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf (stderr, "usage: %s input.wav [modelA-id modelB-id]\n", argv[0]);
        return 2;
    }
    juce::ScopedJuceInitialiser_GUI juceInit;
    const juce::File inputFile (argv[1]);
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

    auto session = std::make_shared<Session>();
    session->initialise();
    auto settings = session->getEnsembleSettings();
    settings.mixAmount = 0.5f;
    if (argc >= 4)
    {
        settings.modelAId = argv[2];
        settings.modelBId = argv[3];
    }
    session->setEnsembleSettings (settings);
    settings = session->getEnsembleSettings();
    if (argc >= 4 && (settings.modelAId != juce::String (argv[2]) || settings.modelBId != juce::String (argv[3])))
    {
        std::fprintf (stderr, "Requested ensemble pair is not valid/eligible\n");
        return 2;
    }
    session->setEnsembleSelected (true);

    JobStatus status;
    const auto* infoA = ModelCatalog::find (settings.modelAId);
    const auto* infoB = ModelCatalog::find (settings.modelBId);
    if (infoA == nullptr || infoB == nullptr)
    {
        std::fprintf (stderr, "Missing ensemble models in catalog\n");
        return 1;
    }
    session->beginJob ("e2e-ensemble-50", ensembleModelId, ensembleDisplayName (infoA->name, infoB->name), true);
    auto job = std::make_unique<SeparationJob> (session, std::move (reader), clip, "e2e-ensemble-50", settings);
    job->launch();
    if (! waitForCompletion (session, status) || status.phase != Phase::Complete)
    {
        std::fprintf (stderr, "Ensemble job failed: %s\n%s\n", status.message.toRawUTF8(), status.errorDetail.toRawUTF8());
        return 1;
    }
    const auto blended = session->getRenderCache();
    if (blended == nullptr || ! blended->isEnsemble || blended->stems.size() != 4)
    {
        std::fprintf (stderr, "Ensemble cache is missing or incomplete\n");
        return 1;
    }
    std::printf ("Ensemble job complete: %s, %lld frames at %.0f Hz, %.2fs (inference %.2fs + blend %.3fs)\n",
                 blended->modelName.toRawUTF8(), static_cast<long long> (blended->frameCount), blended->sampleRate,
                 blended->elapsedSeconds, blended->ensembleInferenceSeconds, blended->ensembleBlendSeconds);
    std::printf ("Progress message: %s\n", status.message.toRawUTF8());
    if (std::abs (blended->frameCount - 240000) > 12 || blended->sampleRate != 48000.0)
    {
        std::fprintf (stderr, "Unexpected frame count/rate for the 5 s test clip\n");
        return 1;
    }
    for (const auto& stem : blended->stems)
    {
        if (stem.audio.getNumSamples() != 240000 || ! std::isfinite (stem.peak) || stem.peak <= 0.0f)
        {
            std::fprintf (stderr, "Stem %s is empty or non-finite\n", stem.id.toRawUTF8());
            return 1;
        }
    }
    const juce::File jobDir (blended->jobDir);
    if (! blended->hasUsableEnsembleParts())
    {
        std::fprintf (stderr, "Retained per-model parts are not usable: %s / %s\n",
                      blended->ensemblePartDirA.toRawUTF8(), blended->ensemblePartDirB.toRawUTF8());
        return 1;
    }
    juce::String error;
    const auto partA = RenderCache::loadFromJobDirectory (juce::File (blended->ensemblePartDirA), error);
    const auto partB = RenderCache::loadFromJobDirectory (juce::File (blended->ensemblePartDirB), error);
    if (partA == nullptr || partB == nullptr)
    {
        std::fprintf (stderr, "Could not load parts: %s\n", error.toRawUTF8());
        return 1;
    }
    const auto residual50 = maxBlendResidual (*blended, *partA, *partB, 0.5f);
    std::printf ("50/50 residual versus (A+B)/2: %.9g\n", residual50);
    if (residual50 > 2.0e-6f)
    {
        std::fprintf (stderr, "50/50 blend does not match the additive weighted sum\n");
        return 1;
    }

    // Mix-only re-blend from the retained part results.
    session->setEnsembleMix (0.25f);
    const auto reblendJobId = juce::String ("e2e-ensemble-reblend-") + juce::Uuid().toString();
    session->beginJob (reblendJobId, ensembleModelId, blended->modelName, true);
    auto reblend = std::make_unique<SeparationJob> (session, blended, 0.25f, reblendJobId);
    reblend->launch();
    if (! waitForCompletion (session, status) || status.phase != Phase::Complete)
    {
        std::fprintf (stderr, "Re-blend job failed: %s\n%s\n", status.message.toRawUTF8(), status.errorDetail.toRawUTF8());
        return 1;
    }
    const auto reblended = session->getRenderCache();
    if (reblended == nullptr || reblended == blended || ! reblended->isEnsemble
        || std::abs (reblended->ensembleMix - 0.25f) > 0.0001f || reblended->jobDir != blended->jobDir)
    {
        std::fprintf (stderr, "Re-blended cache metadata is wrong\n");
        return 1;
    }
    const auto residual25 = maxBlendResidual (*reblended, *partA, *partB, 0.25f);
    std::printf ("Re-blend complete: %s\n", status.message.toRawUTF8());
    std::printf ("75/25 residual versus 0.75*A + 0.25*B: %.9g\n", residual25);
    if (std::abs (reblended->ensembleInferenceSeconds - blended->ensembleInferenceSeconds) > 0.0001
        || residual25 > 2.0e-6f)
    {
        std::fprintf (stderr, "Re-blend did not preserve inference time or match the new weighted sum\n");
        return 1;
    }
    for (const auto& stem : reblended->stems)
    {
        if (stem.audio.getNumSamples() != 240000 || ! std::isfinite (stem.peak) || stem.peak <= 0.0f)
        {
            std::fprintf (stderr, "Re-blended stem %s is invalid\n", stem.id.toRawUTF8());
            return 1;
        }
    }
    job.reset();
    reblend.reset();
    jobDir.deleteRecursively();
    std::printf ("All ensemble end-to-end checks passed.\n");
    return 0;
}
