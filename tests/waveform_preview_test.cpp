// Native unit tests for the original-clip waveform preview and the transport
// cursor mapping. Built only when -DSTEMLINE_BUILD_TESTS=ON; no model weights,
// GPU or ARA host are required.

#include "Engine/PlaybackAnchor.h"
#include "Engine/Session.h"
#include "Engine/WaveformData.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>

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

bool nearlyEqual (float a, float b, float tolerance = 1.0e-4f)
{
    return std::abs (a - b) <= tolerance;
}

std::unique_ptr<juce::AudioFormatReader> writeAndOpen (const juce::File& file,
                                                       const juce::AudioBuffer<float>& audio,
                                                       double sampleRate = 44100.0)
{
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> stream (file.createOutputStream().release());
    if (stream == nullptr)
        return nullptr;
    auto options = juce::AudioFormatWriterOptions {}
                       .withSampleRate (sampleRate)
                       .withNumChannels (audio.getNumChannels())
                       .withBitsPerSample (32)
                       .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint);
    auto writer = wav.createWriterFor (stream, options);
    if (writer == nullptr)
        return nullptr;
    if (! writer->writeFromAudioSampleBuffer (audio, 0, audio.getNumSamples()))
        return nullptr;
    writer.reset();
    stream.reset();
    return std::unique_ptr<juce::AudioFormatReader> (
        wav.createReaderFor (file.createInputStream().release(), true));
}

void testSourceReaderEnvelopeMatchesWorkerContract()
{
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-waveform-preview-test-" + juce::Uuid().toString());
    CHECK (root.createDirectory());
    const auto file = root.getChildFile ("synthetic.wav");

    juce::AudioBuffer<float> audio (2, 1000);
    audio.clear();
    for (int frame = 250; frame < 500; ++frame)
    {
        audio.setSample (0, frame, 1.0f);
        audio.setSample (1, frame, -0.5f);
    }
    for (int frame = 900; frame < 1000; ++frame)
        audio.setSample (0, frame, -0.25f);

    auto reader = writeAndOpen (file, audio);
    CHECK (reader != nullptr);
    if (reader != nullptr)
    {
        const auto overview = WaveformOverview::fromSourceReader (*reader, 10);
        CHECK (overview != nullptr);
        if (overview != nullptr)
        {
            CHECK (overview->phase == WaveformOverview::Phase::Source);
            CHECK (overview->bins == 10);
            CHECK (overview->coveredFraction == 1.0f);
            CHECK (overview->lanes.size() == 1);
            const auto* lane = overview->findLane ("mix");
            CHECK (lane != nullptr);
            if (lane != nullptr)
            {
                CHECK (lane->minima.size() == 10);
                CHECK (lane->maxima.size() == 10);
                // Bins 2-4 hold the loud body, peak-normalized to [+1.0, -0.5]
                // across both channels. Bins 0-1 and 5-8 are silent.
                CHECK (nearlyEqual (lane->maxima[2], 1.0f));
                CHECK (nearlyEqual (lane->minima[2], -0.5f));
                CHECK (nearlyEqual (lane->maxima[4], 1.0f));
                CHECK (nearlyEqual (lane->minima[4], -0.5f));
                CHECK (nearlyEqual (lane->minima[9], -0.25f));
                CHECK (nearlyEqual (lane->maxima[9], 0.0f));
                for (int bin : { 0, 1, 5, 6, 7, 8 })
                {
                    CHECK (nearlyEqual (lane->minima[static_cast<size_t> (bin)], 0.0f));
                    CHECK (nearlyEqual (lane->maxima[static_cast<size_t> (bin)], 0.0f));
                }
            }
        }
    }
    reader.reset();
    root.deleteRecursively();
}

void testSourceReaderStreamsAcrossBlocks()
{
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-waveform-preview-stream-" + juce::Uuid().toString());
    CHECK (root.createDirectory());
    const auto file = root.getChildFile ("long.wav");

    // More than three 32768-frame reader blocks, with silence, a positive
    // body and a louder negative tail. Every envelope bin must be complete.
    const int frames = 100000;
    juce::AudioBuffer<float> audio (2, frames);
    audio.clear();
    for (int frame = 5000; frame < 60000; ++frame)
        audio.setSample (0, frame, 0.5f);
    for (int frame = 70000; frame < frames; ++frame)
        audio.setSample (1, frame, -1.0f);

    auto reader = writeAndOpen (file, audio);
    CHECK (reader != nullptr);
    if (reader != nullptr)
    {
        const auto overview = WaveformOverview::fromSourceReader (*reader, waveformOverviewBins);
        CHECK (overview != nullptr);
        if (overview != nullptr)
        {
            const auto* lane = overview->findLane ("mix");
            CHECK (lane != nullptr);
            if (lane != nullptr)
            {
                CHECK (overview->bins == waveformOverviewBins);
                CHECK (static_cast<int> (lane->minima.size()) == waveformOverviewBins);
                std::vector<float> expectedMin (waveformOverviewBins, 0.0f);
                std::vector<float> expectedMax (waveformOverviewBins, 0.0f);
                float peak = 0.0f;
                for (int bin = 0; bin < waveformOverviewBins; ++bin)
                {
                    const auto start = (static_cast<juce::int64> (bin) * frames) / waveformOverviewBins;
                    const auto end = (static_cast<juce::int64> (bin + 1) * frames) / waveformOverviewBins;
                    float low = std::numeric_limits<float>::infinity();
                    float high = -std::numeric_limits<float>::infinity();
                    for (int frame = static_cast<int> (start); frame < static_cast<int> (end); ++frame)
                    {
                        for (int channel = 0; channel < 2; ++channel)
                        {
                            const auto value = audio.getSample (channel, frame);
                            low = juce::jmin (low, value);
                            high = juce::jmax (high, value);
                        }
                    }
                    if (std::isfinite (low))
                    {
                        expectedMin[static_cast<size_t> (bin)] = low;
                        expectedMax[static_cast<size_t> (bin)] = high;
                        peak = juce::jmax (peak, juce::jmax (std::abs (low), std::abs (high)));
                    }
                }
                CHECK (nearlyEqual (peak, 1.0f));
                for (int bin = 0; bin < waveformOverviewBins; ++bin)
                {
                    CHECK (nearlyEqual (lane->minima[static_cast<size_t> (bin)], expectedMin[static_cast<size_t> (bin)] / peak));
                    CHECK (nearlyEqual (lane->maxima[static_cast<size_t> (bin)], expectedMax[static_cast<size_t> (bin)] / peak));
                }
                CHECK (nearlyEqual (lane->minima[470], -1.0f));
                CHECK (nearlyEqual (lane->maxima[470], 0.0f));
                CHECK (nearlyEqual (lane->maxima[100], 0.5f));
                CHECK (nearlyEqual (lane->maxima[0], 0.0f));
                CHECK (nearlyEqual (lane->minima[479], -1.0f));
            }
        }
    }
    reader.reset();
    root.deleteRecursively();
}

void testSourceReaderSilenceAndCancellation()
{
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-waveform-preview-cancel-" + juce::Uuid().toString());
    CHECK (root.createDirectory());
    const auto file = root.getChildFile ("silence.wav");
    juce::AudioBuffer<float> audio (2, 100000);
    audio.clear();
    auto reader = writeAndOpen (file, audio);
    CHECK (reader != nullptr);
    if (reader != nullptr)
    {
        const auto silent = WaveformOverview::fromSourceReader (*reader, 32);
        CHECK (silent != nullptr);
        if (silent != nullptr)
        {
            const auto* lane = silent->findLane ("mix");
            CHECK (lane != nullptr);
            if (lane != nullptr)
            {
                for (int bin = 0; bin < 32; ++bin)
                {
                    CHECK (lane->minima[static_cast<size_t> (bin)] == 0.0f);
                    CHECK (lane->maxima[static_cast<size_t> (bin)] == 0.0f);
                }
            }
        }

        // The loader abandons a read promptly when its clip is superseded.
        int polls = 0;
        const auto cancelled = WaveformOverview::fromSourceReader (*reader, 32, [&polls]
        {
            return ++polls > 1;
        });
        CHECK (cancelled == nullptr);
        CHECK (polls >= 2);
    }
    reader.reset();
    root.deleteRecursively();
}

std::shared_ptr<WaveformOverview> makePreview()
{
    auto overview = std::make_shared<WaveformOverview>();
    overview->phase = WaveformOverview::Phase::Source;
    overview->bins = 4;
    overview->coveredFraction = 1.0f;
    WaveformLane lane;
    lane.id = "mix";
    lane.minima.assign (4, -0.5f);
    lane.maxima.assign (4, 1.0f);
    overview->lanes.push_back (std::move (lane));
    return overview;
}

void testSessionPreviewTokensSurviveJobLifecycle()
{
    Session session;
    session.initialise();
    CHECK (session.getSourceWaveform() == nullptr);

    const auto preview = makePreview();
    session.beginSourceWaveformPreview (7);
    session.acceptSourceWaveformPreview (6, preview); // stale clip token
    CHECK (session.getSourceWaveform() == nullptr);
    session.acceptSourceWaveformPreview (7, preview);
    CHECK (session.getSourceWaveform() == preview);

    // Starting and failing another job must not take the original clip
    // waveform away: it is independent of separation.
    session.beginJob ("job-1", "htdemucs-4", "HTDemucs 4");
    CHECK (session.getSourceWaveform() == preview);
    session.failJob ("job-1", "Failed", "detail");
    CHECK (session.getSourceWaveform() == preview);
    session.beginJob ("job-2", "htdemucs-4", "HTDemucs 4");
    session.finishCancelled ("job-2");
    CHECK (session.getSourceWaveform() == preview);

    // A replacement clip invalidates late results from the previous reader.
    session.beginSourceWaveformPreview (8);
    CHECK (session.getSourceWaveform() == nullptr);
    session.acceptSourceWaveformPreview (7, preview);
    CHECK (session.getSourceWaveform() == nullptr);
    session.acceptSourceWaveformPreview (8, preview);
    CHECK (session.getSourceWaveform() == preview);
    session.clearSourceWaveformPreview();
    CHECK (session.getSourceWaveform() == nullptr);
}

void writeFooterTestJob (const juce::File& jobDir, const juce::String& elapsedJson)
{
    CHECK (jobDir.createDirectory());
    const auto stemsDir = jobDir.getChildFile ("stems");
    CHECK (stemsDir.createDirectory());

    juce::AudioBuffer<float> audio (2, 64);
    audio.clear();
    for (int frame = 0; frame < audio.getNumSamples(); ++frame)
    {
        audio.setSample (0, frame, 0.25f);
        audio.setSample (1, frame, -0.25f);
    }
    auto reader = writeAndOpen (stemsDir.getChildFile ("vocals.wav"), audio, 48000.0);
    CHECK (reader != nullptr);
    reader.reset();

    juce::String manifest = "{\n"
                            "  \"schema\": 1,\n"
                            "  \"jobId\": \"footer-test\",\n"
                            "  \"modelId\": \"bs-roformer-vocals\",\n"
                            "  \"modelName\": \"BS-RoFormer Vocals\",\n"
                            "  \"modelType\": \"bs_roformer\",\n"
                            "  \"device\": \"mlx-metal\",\n"
                            "  \"sampleRate\": 48000.0,\n"
                            "  \"frameCount\": 64,\n"
                            "  \"channels\": 2,\n"
                            "  \"sourceSampleRate\": 48000.0,\n"
                            "  \"sourceFrameCount\": 64";
    if (elapsedJson.isNotEmpty())
        manifest += ",\n  \"elapsedSeconds\": " + elapsedJson;
    manifest += ",\n  \"stems\": [\n"
                "    {\"id\":\"vocals\",\"label\":\"Vocals\",\"file\":\"stems/vocals.wav\",\"peak\":0.25,\"frames\":64}\n"
                "  ]\n}\n";
    CHECK (jobDir.getChildFile ("manifest.json").replaceWithText (manifest, false, false, "\n"));
}

void testFooterElapsedTimeWording()
{
    // Fresh single-model completion: a positive finite elapsed time is shown;
    // unknown values (zero, negative, NaN or infinite) omit the suffix instead
    // of claiming a misleading "0.0s on Metal".
    struct FreshCase
    {
        double elapsedSeconds;
        const char* expectedMessage;
        double expectedStatusSeconds;
    };
    const FreshCase freshCases[] = {
        { 8.87, "Stems ready  /  8.9s on Metal", 8.87 },
        { 5.6877, "Stems ready  /  5.7s on Metal", 5.6877 },
        { 0.0, "Stems ready", 0.0 },
        { -1.5, "Stems ready", 0.0 },
        { std::numeric_limits<double>::quiet_NaN(), "Stems ready", 0.0 },
        { std::numeric_limits<double>::infinity(), "Stems ready", 0.0 },
    };
    for (const auto& c : freshCases)
    {
        auto cache = std::make_shared<RenderCache>();
        cache->modelId = "bs-roformer-vocals";
        cache->modelName = "BS-RoFormer Vocals";
        cache->architecture = "bs_roformer";
        cache->device = "mlx-metal";
        cache->elapsedSeconds = c.elapsedSeconds;
        Session session;
        session.initialise();
        session.beginJob ("fresh-job", "bs-roformer-vocals", "BS-RoFormer Vocals", false);
        session.completeJob ("fresh-job", cache);
        const auto status = session.getStatus();
        CHECK (status.phase == Phase::Complete);
        CHECK (status.message == juce::String (c.expectedMessage));
        CHECK (status.elapsedSeconds == c.expectedStatusSeconds);
    }

    // Restored caches: a positive persisted duration is shown; missing, zero
    // and negative values omit the suffix.
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-footer-wording-" + juce::Uuid().toString());
    CHECK (root.createDirectory());
    struct RestoreCase
    {
        const char* elapsedJson;
        const char* expectedMessage;
        double expectedSeconds;
        double expectedCacheSeconds;
    };
    const RestoreCase restoreCases[] = {
        { "6.24", "Restored cached stems  /  6.2s on Metal", 6.24, 6.24 },
        { "", "Restored cached stems", 0.0, 0.0 },
        { "0.0", "Restored cached stems", 0.0, 0.0 },
        { "-2.5", "Restored cached stems", 0.0, -2.5 },
    };
    int index = 0;
    for (const auto& c : restoreCases)
    {
        const auto jobDir = root.getChildFile ("job-" + juce::String (index++));
        writeFooterTestJob (jobDir, c.elapsedJson);

        auto* archive = new juce::DynamicObject();
        archive->setProperty ("archiveSchema", 1);
        archive->setProperty ("cacheJobDirectory", jobDir.getFullPathName());
        const auto state = juce::JSON::toString (juce::var (archive), true);

        Session restored;
        restored.initialise();
        CHECK (restored.applySerialisedState (state));
        const auto cache = restored.getRenderCache();
        const auto status = restored.getStatus();
        CHECK (cache != nullptr);
        CHECK (status.phase == Phase::Complete);
        CHECK (status.message == juce::String (c.expectedMessage));
        CHECK (status.elapsedSeconds == c.expectedSeconds);
        if (cache != nullptr)
            CHECK (cache->elapsedSeconds == c.expectedCacheSeconds);
    }
    root.deleteRecursively();
}

void testJobCancelableState()
{
    Session session;
    session.initialise();

    session.beginJob ("commit-job", "bs-roformer-vocals", "BS-RoFormer Vocals");
    auto status = session.getStatus();
    CHECK (status.isBusy());
    CHECK (status.cancelable);
    CHECK (status.stage == "preparing");

    session.reportJobProgress ("commit-job", "loading_results", 0.99f, "Loading stems into the ARA playback cache");
    CHECK (session.getStatus().cancelable);

    // Once the job crosses its atomic commit point, Cancel is withdrawn before
    // the result is published. Stale/unknown job IDs cannot affect the state.
    session.markJobCommitting ("other-job");
    CHECK (session.getStatus().cancelable);
    session.markJobCommitting ("commit-job");
    status = session.getStatus();
    CHECK (! status.cancelable);
    CHECK (status.stage == "committing");
    CHECK (status.progress >= 0.997f);
    CHECK (status.message == "Finalizing result...");
    session.reportJobProgress ("commit-job", "committing", 0.999f, "Publishing result");
    status = session.getStatus();
    CHECK (! status.cancelable);
    session.completeJob ("commit-job", nullptr, "Done");
    status = session.getStatus();
    CHECK (status.phase == Phase::Complete);
    CHECK (! status.cancelable);

    // Every new job starts cancelable again; terminal states are not.
    session.beginJob ("cancel-job", "bs-roformer-vocals", "BS-RoFormer Vocals");
    CHECK (session.getStatus().cancelable);
    session.finishCancelled ("cancel-job");
    CHECK (! session.getStatus().cancelable);
    CHECK (session.getStatus().phase == Phase::Cancelled);

    session.beginJob ("fail-job", "bs-roformer-vocals", "BS-RoFormer Vocals");
    CHECK (session.getStatus().cancelable);
    session.failJob ("fail-job", "Failed", "detail");
    CHECK (! session.getStatus().cancelable);
    CHECK (session.getStatus().phase == Phase::Failed);
}

void testPlaybackAnchorAtSessionStart()
{
    PlaybackAnchorState anchor;
    const auto report = [duration = 5.0] (float fraction, bool playing, bool fresh = true,
                                          bool reported = true, bool scrubbing = false,
                                          bool localPending = false)
    {
        return PlaybackAnchorState::Inputs { fraction, fresh, playing, reported,
                                             scrubbing, localPending, duration };
    };
    const auto anchorIs = [&anchor] (float expected)
    {
        return anchor.hasAnchor && nearlyEqual (anchor.anchorFraction, expected, 1.0e-5f);
    };

    // Stopped at the session's first sample, REAPER reports the parked cursor
    // at fraction 0. The first playing poll arrives a UI frame later, already
    // ~0.16 s (0.032 of a 5 s clip) into the run. That startup advance must
    // not drag the blue play-position head into the clip.
    anchor.update (report (0.0f, false));
    CHECK (anchorIs (0.0f));
    CHECK (anchor.anchorConfirmedAtRest);
    anchor.update (report (0.032f, true));
    CHECK (anchorIs (0.0f));
    CHECK (anchor.anchorConfirmedAtRest);
    for (const auto moving : { 0.1f, 0.35f, 0.8f, 1.0f })
    {
        anchor.update (report (moving, true));
        CHECK (anchorIs (0.0f));
    }
    // A transport wrap back to the start is still the same run: the anchor
    // remains at the original playback start instead of following the wrap.
    anchor.update (report (0.0f, true));
    CHECK (anchorIs (0.0f));
    // Stop reports the parked cursor again; it stays confirmed for the next run.
    anchor.update (report (0.0f, false));
    CHECK (anchorIs (0.0f));
    CHECK (anchor.anchorConfirmedAtRest);

    // Normal playback resumes from a parked mid-clip cursor (0.4): the first
    // poll is 0.49 s ahead but within the startup grace, so the exact parked
    // position is retained; 0.52 s ahead is treated as a different start.
    PlaybackAnchorState grace;
    grace.update (report (0.4f, false));
    grace.update (report (0.4f + static_cast<float> (0.49 / 5.0), true));
    CHECK (grace.hasAnchor && nearlyEqual (grace.anchorFraction, 0.4f, 1.0e-5f));
    CHECK (grace.anchorConfirmedAtRest);

    PlaybackAnchorState moved;
    moved.update (report (0.4f, false));
    moved.update (report (0.4f + static_cast<float> (0.52 / 5.0), true));
    CHECK (moved.hasAnchor);
    CHECK (nearlyEqual (moved.anchorFraction, 0.4f + static_cast<float> (0.52 / 5.0), 1.0e-5f));
    CHECK (! moved.anchorConfirmedAtRest);
    moved.update (report (0.9f, true));
    CHECK (nearlyEqual (moved.anchorFraction, 0.4f + static_cast<float> (0.52 / 5.0), 1.0e-5f));

    // A parked cursor may move while stopped; the anchor follows that exact
    // new position and is confirmed at rest.
    PlaybackAnchorState parkedMove;
    parkedMove.update (report (0.0f, false));
    parkedMove.update (report (0.75f, false));
    CHECK (parkedMove.hasAnchor && nearlyEqual (parkedMove.anchorFraction, 0.75f, 1.0e-5f));
    CHECK (parkedMove.anchorConfirmedAtRest);

    // Hosts that do not report a parked cursor: the first observed run position
    // seeds the anchor, but it stays unconfirmed so the next run still updates.
    PlaybackAnchorState noParkedReport;
    noParkedReport.update (report (0.032f, true));
    CHECK (noParkedReport.hasAnchor && nearlyEqual (noParkedReport.anchorFraction, 0.032f, 1.0e-5f));
    CHECK (! noParkedReport.anchorConfirmedAtRest);
    noParkedReport.update (report (0.6f, true));
    CHECK (nearlyEqual (noParkedReport.anchorFraction, 0.032f, 1.0e-5f));
    noParkedReport.update (report (-1.0f, false, false, false));
    CHECK (noParkedReport.hasAnchor && nearlyEqual (noParkedReport.anchorFraction, 0.032f, 1.0e-5f));
    noParkedReport.update (report (0.52f, true));
    CHECK (nearlyEqual (noParkedReport.anchorFraction, 0.52f, 1.0e-5f));
    CHECK (! noParkedReport.anchorConfirmedAtRest);

    // An in-plugin seek/scrub anchor is exact and also survives the first late
    // playback poll; a scrubbing or pending local restart never overwrites it.
    PlaybackAnchorState seeked;
    seeked.noteSeekAnchor (0.4f);
    CHECK (seeked.hasAnchor && seeked.anchorConfirmedAtRest);
    seeked.update (report (0.432f, true));
    CHECK (seeked.hasAnchor && nearlyEqual (seeked.anchorFraction, 0.4f, 1.0e-5f));
    seeked.update (report (0.7f, true));
    CHECK (nearlyEqual (seeked.anchorFraction, 0.4f, 1.0e-5f));

    PlaybackAnchorState pendingRestart;
    pendingRestart.update (report (0.1f, false));
    pendingRestart.update (report (0.2f, true, true, true, false, true));
    CHECK (nearlyEqual (pendingRestart.anchorFraction, 0.1f, 1.0e-5f));
    pendingRestart.update (report (0.25f, true));
    CHECK (nearlyEqual (pendingRestart.anchorFraction, 0.1f, 1.0e-5f));

    PlaybackAnchorState scrubbed;
    scrubbed.update (report (0.1f, false));
    scrubbed.update (report (0.9f, true, true, true, true, false));
    CHECK (scrubbed.hasAnchor && nearlyEqual (scrubbed.anchorFraction, 0.1f, 1.0e-5f));

    // A run that starts outside the clip has no in-clip anchor, even when it
    // later travels through the region; a parked-outside poll hides the old one.
    PlaybackAnchorState outside;
    outside.update (report (0.4f, false));
    outside.update (report (-1.0f, true, false, true));
    CHECK (! outside.hasAnchor);
    CHECK (outside.hostRunStartedOutsideClip);
    outside.update (report (0.02f, true));
    CHECK (! outside.hasAnchor);
    outside.update (report (-1.0f, false, false, true));
    CHECK (! outside.hasAnchor);
}

void testLivePartialFrontFollowsDeliveredCoverage()
{
    // Before any partial prediction lands there is no progression front.
    CHECK (livePartialCoverageFraction (nullptr) == 0.0f);
    WaveformOverview source;
    source.phase = WaveformOverview::Phase::Source;
    source.coveredFraction = 1.0f;
    CHECK (livePartialCoverageFraction (&source) == 0.0f);
    WaveformOverview finalOverview;
    finalOverview.phase = WaveformOverview::Phase::Final;
    finalOverview.coveredFraction = 1.0f;
    CHECK (livePartialCoverageFraction (&finalOverview) == 0.0f);

    WaveformOverview partial;
    partial.phase = WaveformOverview::Phase::Partial;
    partial.coveredFraction = 0.0f;
    CHECK (livePartialCoverageFraction (&partial) == 0.0f);

    // The front is exactly the coverage of the currently delivered partial
    // snapshot. It cannot run ahead of the real colored bins on a timer or on
    // overall worker/ensemble progress: with only ~18% of a long clip delivered
    // it stays at ~18%, not near the end.
    for (const auto covered : { 0.185f, 0.31f, 0.502f, 0.76f, 1.0f })
    {
        partial.coveredFraction = covered;
        CHECK (nearlyEqual (livePartialCoverageFraction (&partial), covered, 1.0e-6f));
    }

    // Out-of-range snapshot values clamp safely; a missing partial snapshot
    // (for example the start of an ensemble's second model) returns to zero,
    // matching the cleared partial lanes.
    partial.coveredFraction = -0.25f;
    CHECK (livePartialCoverageFraction (&partial) == 0.0f);
    partial.coveredFraction = 1.75f;
    CHECK (livePartialCoverageFraction (&partial) == 1.0f);
    CHECK (livePartialCoverageFraction (nullptr) == 0.0f);
}

void testPlaybackCursorAndMapping()
{
    Session session;
    CHECK (! session.getPlaybackCursor().valid);

    session.reportPlaybackCursor (0.25f, true);
    auto cursor = session.getPlaybackCursor();
    CHECK (cursor.valid);
    CHECK (cursor.playing);
    CHECK (nearlyEqual (cursor.clipFraction, 0.25f));
    const auto firstSequence = cursor.sequence;
    CHECK (firstSequence > 0);

    session.reportPlaybackCursor (0.5f, false);
    cursor = session.getPlaybackCursor();
    CHECK (cursor.valid);
    CHECK (! cursor.playing);
    CHECK (nearlyEqual (cursor.clipFraction, 0.5f));
    CHECK (cursor.sequence != firstSequence);

    for (const auto invalid : { -0.1f, 1.5f, std::numeric_limits<float>::quiet_NaN() })
    {
        session.reportPlaybackCursor (invalid, true);
        CHECK (! session.getPlaybackCursor().valid);
    }
    session.clearPlaybackCursor();
    CHECK (! session.getPlaybackCursor().valid);

    // Full source at a different renderer rate: 44.1 kHz source, 48 kHz
    // timeline. Halfway through the region is halfway through the source.
    const juce::Range<juce::int64> full { 48000, 48000 + 96000 };
    CHECK (nearlyEqual (sourceFractionForPlaybackSample (48000, full, 0, 88200, 88200), 0.0f));
    CHECK (nearlyEqual (sourceFractionForPlaybackSample (96000, full, 0, 88200, 88200), 0.5f));
    CHECK (sourceFractionForPlaybackSample (48000 + 96000, full, 0, 88200, 88200) < 0.0f);
    CHECK (sourceFractionForPlaybackSample (47999, full, 0, 88200, 88200) < 0.0f);

    // A trimmed playback region maps only its visible portion of the source.
    const juce::Range<juce::int64> trimmedPlayback { 5000, 7000 };
    CHECK (nearlyEqual (sourceFractionForPlaybackSample (5000, trimmedPlayback, 11025, 33075, 44100), 0.25f));
    CHECK (nearlyEqual (sourceFractionForPlaybackSample (6000, trimmedPlayback, 11025, 33075, 44100), 0.5f));
    CHECK (nearlyEqual (sourceFractionForPlaybackSample (6999, trimmedPlayback, 11025, 33075, 44100), 0.75f, 0.001f));

    // Degenerate ranges are rejected rather than drawing a misleading head.
    CHECK (sourceFractionForPlaybackSample (0, {}, 0, 100, 100) < 0.0f);
    CHECK (sourceFractionForPlaybackSample (0, { 0, 100 }, 100, 100, 100) < 0.0f);
    CHECK (sourceFractionForPlaybackSample (0, { 0, 100 }, 0, 100, 0) < 0.0f);
}

void testReverseMappingForPluginScrubbing()
{
    double seconds = 0.0;
    float resolved = 0.0f;

    // Whole source, 48 kHz-style renderer timeline over a 44.1 kHz source.
    CHECK (sourceFractionToPlaybackTime (0.0f, 10.0, 8.0, 0, 88200, 88200, seconds, resolved));
    CHECK (std::abs (seconds - 10.0) < 1.0e-9);
    CHECK (nearlyEqual (resolved, 0.0f));
    CHECK (sourceFractionToPlaybackTime (0.5f, 10.0, 8.0, 0, 88200, 88200, seconds, resolved));
    CHECK (std::abs (seconds - 14.0) < 1.0e-9);
    CHECK (nearlyEqual (resolved, 0.5f));
    CHECK (sourceFractionToPlaybackTime (1.0f, 10.0, 8.0, 0, 88200, 88200, seconds, resolved));
    CHECK (std::abs (seconds - 18.0) < 1.0e-9);
    CHECK (nearlyEqual (resolved, 1.0f));

    // Requests outside the clip clamp to its edges.
    CHECK (sourceFractionToPlaybackTime (-0.25f, 10.0, 8.0, 0, 88200, 88200, seconds, resolved));
    CHECK (std::abs (seconds - 10.0) < 1.0e-9);
    CHECK (nearlyEqual (resolved, 0.0f));
    CHECK (sourceFractionToPlaybackTime (1.25f, 10.0, 8.0, 0, 88200, 88200, seconds, resolved));
    CHECK (std::abs (seconds - 18.0) < 1.0e-9);
    CHECK (nearlyEqual (resolved, 1.0f));

    // A trimmed playback region clamps to its visible slice of the waveform.
    // Region 25%..75% of the source occupies host playback time 100..120 s.
    CHECK (sourceFractionToPlaybackTime (0.1f, 100.0, 20.0, 11025, 33075, 44100, seconds, resolved));
    CHECK (std::abs (seconds - 100.0) < 1.0e-9);
    CHECK (nearlyEqual (resolved, 0.25f));
    CHECK (sourceFractionToPlaybackTime (0.5f, 100.0, 20.0, 11025, 33075, 44100, seconds, resolved));
    CHECK (std::abs (seconds - 110.0) < 1.0e-9);
    CHECK (nearlyEqual (resolved, 0.5f));
    CHECK (sourceFractionToPlaybackTime (0.9f, 100.0, 20.0, 11025, 33075, 44100, seconds, resolved));
    CHECK (std::abs (seconds - 120.0) < 1.0e-9);
    CHECK (nearlyEqual (resolved, 0.75f));
    CHECK (sourceFractionToPlaybackTime (0.5f, 100.0, 20.0, 11025, 33075, 44100, seconds, resolved));
    CHECK (sourceFractionToPlaybackTime (0.5f, 40.0, 20.0, 0, 44100, 44100, seconds, resolved));
    CHECK (std::abs (seconds - 50.0) < 1.0e-9);

    // The seek time maps back through the renderer's timeline coordinates to
    // the same point in the original clip (44.1 kHz source, 48 kHz renderer).
    const auto rendererSeconds = sourceFractionToPlaybackTime (0.5f, 40.0, 20.0, 0, 88200, 88200, seconds, resolved);
    CHECK (rendererSeconds);
    CHECK (sourceFractionToPlaybackTime (0.5f, 40.0, 20.0, 0, 88200, 88200, seconds, resolved));
    const auto timelineSample = static_cast<juce::int64> (std::llround (seconds * 48000.0));
    const auto playbackRange = juce::Range<juce::int64>::withStartAndLength (
        static_cast<juce::int64> (std::llround (40.0 * 48000.0)),
        static_cast<juce::int64> (std::llround (20.0 * 48000.0)));
    CHECK (nearlyEqual (sourceFractionForPlaybackSample (timelineSample, playbackRange, 0, 88200, 88200), 0.5f));

    // Invalid regions fail closed rather than asking the host for a bogus time.
    CHECK (! sourceFractionToPlaybackTime (0.5f, 0.0, 0.0, 0, 100, 100, seconds, resolved));
    CHECK (! sourceFractionToPlaybackTime (0.5f, 0.0, 10.0, 100, 100, 100, seconds, resolved));
    CHECK (! sourceFractionToPlaybackTime (0.5f, 0.0, 10.0, 0, 100, 0, seconds, resolved));
    CHECK (! sourceFractionToPlaybackTime (0.5f, 0.0, 10.0, -200, -100, 100, seconds, resolved));
    CHECK (! sourceFractionToPlaybackTime (0.5f, 0.0, 10.0, 100, 200, 100, seconds, resolved));
    CHECK (! sourceFractionToPlaybackTime (std::numeric_limits<float>::quiet_NaN(), 0.0, 10.0, 0, 100, 100, seconds, resolved));
    CHECK (! sourceFractionToPlaybackTime (0.5f, 0.0, std::numeric_limits<double>::quiet_NaN(), 0, 100, 100, seconds, resolved));
}

void testDawHeadOutsideClipPinsToOuterBorder()
{
    // Whole clip on the host timeline: before it pins left, after it pins right.
    const juce::Range<juce::int64> full { 48000, 48000 + 96000 };
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (0, full, 0, 88200, 88200), 0.0f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (47999, full, 0, 88200, 88200), 0.0f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (48000, full, 0, 88200, 88200), 0.0f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (96000, full, 0, 88200, 88200), 0.5f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (48000 + 95999, full, 0, 88200, 88200), 0.99999f, 0.0001f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (48000 + 96000, full, 0, 88200, 88200), 1.0f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (1000000, full, 0, 88200, 88200), 1.0f));

    // A trimmed region still reports its visible source position when inside;
    // outside the plugin range the displayed head reaches the outer borders.
    const juce::Range<juce::int64> trimmedPlayback { 5000, 7000 };
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (4999, trimmedPlayback, 11025, 33075, 44100), 0.0f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (5000, trimmedPlayback, 11025, 33075, 44100), 0.25f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (6000, trimmedPlayback, 11025, 33075, 44100), 0.5f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (7000, trimmedPlayback, 11025, 33075, 44100), 1.0f));
    CHECK (nearlyEqual (pinnedSourceFractionForPlaybackSample (9000, trimmedPlayback, 11025, 33075, 44100), 1.0f));

    // Invalid region geometry still fails closed rather than drawing a border.
    CHECK (pinnedSourceFractionForPlaybackSample (0, {}, 0, 100, 100) < 0.0f);
    CHECK (pinnedSourceFractionForPlaybackSample (0, { 0, 100 }, 100, 100, 100) < 0.0f);
    CHECK (pinnedSourceFractionForPlaybackSample (0, { 0, 100 }, 0, 100, 0) < 0.0f);
}
} // namespace

int main()
{
    testSourceReaderEnvelopeMatchesWorkerContract();
    testSourceReaderStreamsAcrossBlocks();
    testSourceReaderSilenceAndCancellation();
    testSessionPreviewTokensSurviveJobLifecycle();
    testFooterElapsedTimeWording();
    testJobCancelableState();
    testPlaybackAnchorAtSessionStart();
    testLivePartialFrontFollowsDeliveredCoverage();
    testPlaybackCursorAndMapping();
    testReverseMappingForPluginScrubbing();
    testDawHeadOutsideClipPinsToOuterBorder();
    if (failures == 0)
        std::printf ("All waveform preview tests passed.\n");
    else
        std::fprintf (stderr, "%d waveform preview check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
