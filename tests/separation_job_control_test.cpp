// Fast native tests for SeparationJob cancellation/commit control and shutdown.
//
// The test executable doubles as a fake native MLX helper (invoked with
// --bs-job by SeparationJob through STEMLINE_NATIVE_HELPER). No real weights,
// GPU or MLX library are required. The fake helper can write a small valid
// result, sleep until cancelled, or emit a large stem that makes the final
// cache decode long enough to deterministically cancel/destroy during it.
//
// Built only when -DSTEMLINE_BUILD_TESTS=ON.

#include "AppPaths.h"
#include "Engine/SeparationJob.h"
#include "Engine/Session.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_events/juce_events.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <fcntl.h>
#include <unistd.h>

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

void setEnv (const char* name, const std::string& value)
{
    if (value.empty())
        unsetenv (name);
    else
        setenv (name, value.c_str(), 1);
}

std::string envValue (const char* name)
{
    const auto* value = std::getenv (name);
    return value != nullptr ? std::string (value) : std::string();
}

juce::File tempRoot()
{
    return juce::File::getSpecialLocation (juce::File::tempDirectory)
        .getChildFile ("stemline-job-control-" + juce::Uuid().toString());
}

juce::File testExecutable()
{
    return juce::File::getSpecialLocation (juce::File::currentExecutableFile);
}

/** Writes a deterministic float32 stereo WAV in bounded memory chunks. */
bool writeStemWav (const juce::File& file, juce::int64 frames, double sampleRate)
{
    if (! file.getParentDirectory().createDirectory())
        return false;
    file.deleteFile();
    std::unique_ptr<juce::OutputStream> stream (file.createOutputStream().release());
    if (stream == nullptr)
        return false;
    juce::WavAudioFormat wav;
    auto options = juce::AudioFormatWriterOptions {}
                       .withSampleRate (sampleRate)
                       .withNumChannels (2)
                       .withBitsPerSample (32)
                       .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint);
    auto writer = wav.createWriterFor (stream, options);
    if (writer == nullptr)
        return false;
    constexpr int block = 16384;
    juce::AudioBuffer<float> audio (2, block);
    for (juce::int64 start = 0; start < frames; start += block)
    {
        const auto count = static_cast<int> (juce::jmin<juce::int64> (block, frames - start));
        audio.clear();
        for (int i = 0; i < count; ++i)
        {
            const auto value = static_cast<float> (std::sin (static_cast<double> (start + i) * 0.01) * 0.1);
            audio.setSample (0, i, value);
            audio.setSample (1, i, value);
        }
        if (! writer->writeFromAudioSampleBuffer (audio, 0, count))
            return false;
    }
    writer->flush();
    writer.reset();
    stream.reset();
    return file.existsAsFile() && file.getSize() > 44;
}

std::string escapedJson (const std::string& text)
{
    std::string escaped;
    for (const auto c : text)
    {
        if (c == '"' || c == '\\')
            escaped += '\\';
        escaped += c;
    }
    return escaped;
}

/** Fake native helper mode. argv follows stdout/helper's own --bs-job layout. */
int runFakeNativeJob (int argc, char** argv)
{
    if (argc < 8)
        return 2;
    const std::string input = argv[3];
    const juce::File jobDir (argv[4]);
    const auto targetRate = std::atof (argv[5]);
    const auto targetFrames = std::atoll (argv[6]);
    const std::string modelName = argv[7];
    const std::string modelId = argc >= 9 ? argv[8] : "bs-roformer-vocals";

    const auto marker = envValue ("STEMLINE_FAKE_MARKER");
    if (! marker.empty())
    {
        juce::File (marker).replaceWithText ("started\n");
        std::this_thread::sleep_for (std::chrono::seconds (30));
        return 0;
    }

    auto frames = targetFrames;
    const auto largeFrames = envValue ("STEMLINE_FAKE_LARGE_FRAMES");
    if (! largeFrames.empty())
        frames = std::atoll (largeFrames.c_str());
    if (frames <= 0)
        return 3;

    const auto stemsDir = jobDir.getChildFile ("stems");
    if (! stemsDir.createDirectory())
        return 4;
    const auto stemFile = stemsDir.getChildFile ("vocals.wav");
    if (! writeStemWav (stemFile, frames, targetRate))
        return 5;

    const auto sourceRate = 44100.0;
    const auto sourceFrames = static_cast<juce::int64> (std::llround (static_cast<double> (frames) * sourceRate / targetRate));
    const auto manifest = jobDir.getChildFile ("manifest.json");
    std::ofstream out (manifest.getFullPathName().toRawUTF8(), std::ios::binary | std::ios::trunc);
    if (! out)
        return 6;
    out << "{\n"
        << "  \"schema\": 1,\n"
        << "  \"workerVersion\": \"0.4.0-native\",\n"
        << "  \"jobId\": \"" << escapedJson (jobDir.getFileName().toStdString()) << "\",\n"
        << "  \"modelId\": \"" << escapedJson (modelId) << "\",\n"
        << "  \"modelName\": \"" << escapedJson (modelName) << "\",\n"
        << "  \"modelType\": \"bs_roformer\",\n"
        << "  \"device\": \"mlx-metal\",\n"
        << "  \"nativeHelper\": true,\n"
        << "  \"sampleRate\": " << targetRate << ",\n"
        << "  \"frameCount\": " << frames << ",\n"
        << "  \"channels\": 2,\n"
        << "  \"sourceSampleRate\": " << sourceRate << ",\n"
        << "  \"sourceFrameCount\": " << sourceFrames << ",\n"
        << "  \"elapsedSeconds\": 0.125,\n"
        << "  \"stems\": [\n"
        << "    {\"id\":\"vocals\",\"label\":\"Vocals\",\"file\":\"stems/vocals.wav\",\"peak\":0.1,\"frames\":" << frames << "}\n"
        << "  ]\n"
        << "}\n";
    out.close();
    if (! manifest.existsAsFile())
        return 7;

    std::printf ("STEMLINE_EVENT {\"type\":\"environment\",\"mlxVersion\":\"0.33.0\",\"device\":\"mlx-metal\"}\n");
    std::printf ("STEMLINE_EVENT {\"type\":\"stem\",\"id\":\"vocals\",\"label\":\"Vocals\",\"file\":\"stems/vocals.wav\",\"peak\":0.1,\"frames\":%lld}\n",
                 static_cast<long long> (frames));
    std::printf ("STEMLINE_EVENT {\"type\":\"complete\",\"workerVersion\":\"0.4.0-native\",\"device\":\"mlx-metal\",\"stems\":1}\n");
    std::fflush (stdout);
    juce::ignoreUnused (input);
    return 0;
}

struct SessionFixture
{
    juce::File root { tempRoot() };
    std::shared_ptr<Session> session { std::make_shared<Session>() };
    ClipInfo clip;
    juce::File sourceFile { root.getChildFile ("source.wav") };

    SessionFixture()
    {
        CHECK (root.createDirectory());
        setEnv ("STEMLINE_DATA_DIR", root.getFullPathName().toStdString());
        setEnv ("STEMLINE_NATIVE_HELPER", testExecutable().getFullPathName().toStdString());
        setEnv ("STEMLINE_FAKE_MARKER", {});
        setEnv ("STEMLINE_FAKE_LARGE_FRAMES", {});

        const auto modelDir = root.getChildFile ("models").getChildFile ("bs-roformer-vocals");
        CHECK (modelDir.createDirectory());
        CHECK (modelDir.getChildFile ("native.safetensors").replaceWithText (std::string (64, 'x')));
        CHECK (modelDir.getChildFile ("config.yaml").replaceWithText ("model: control-test\n"));
        const auto* info = ModelCatalog::find ("bs-roformer-vocals");
        CHECK (info != nullptr);
        if (info != nullptr)
        {
            // Sparse pinned-size original so isModelInstalled() accepts the
            // fixture without writing hundreds of megabytes.
            const auto original = modelDir.getChildFile (info->weightFilename);
            original.deleteFile();
            const auto fd = ::open (original.getFullPathName().toRawUTF8(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
            CHECK (fd >= 0);
            if (fd >= 0)
            {
                CHECK (::ftruncate (fd, static_cast<off_t> (info->weightSizeBytes)) == 0);
                ::close (fd);
            }
        }
        CHECK (writeStemWav (sourceFile, 4800, 44100.0));

        clip.valid = true;
        clip.sourceCount = 1;
        clip.name = "Control Test";
        clip.sampleRate = 44100.0;
        clip.numChannels = 2;
        clip.frameCount = 4800;
        clip.durationSeconds = 4800.0 / 44100.0;
        clip.renderSampleRate = 48000.0;

        session->initialise();
        session->setClipInfo (clip);
    }

    ~SessionFixture()
    {
        setEnv ("STEMLINE_DATA_DIR", {});
        setEnv ("STEMLINE_NATIVE_HELPER", {});
        setEnv ("STEMLINE_FAKE_MARKER", {});
        setEnv ("STEMLINE_FAKE_LARGE_FRAMES", {});
        root.deleteRecursively();
    }

    std::unique_ptr<juce::AudioFormatReader> makeSourceReader() const
    {
        juce::WavAudioFormat wav;
        return std::unique_ptr<juce::AudioFormatReader> (
            wav.createReaderFor (sourceFile.createInputStream().release(), true));
    }

    std::unique_ptr<SeparationJob> startJob (const juce::String& id)
    {
        auto reader = makeSourceReader();
        if (reader == nullptr)
            return {};
        session->beginJob (id, "bs-roformer-vocals", "BS-RoFormer Vocals");
        auto job = std::make_unique<SeparationJob> (session, std::move (reader), clip, id);
        job->launch();
        return job;
    }

    JobStatus waitFor (bool (*predicate) (const JobStatus&), int timeoutMs = 8000) const
    {
        const auto start = std::chrono::steady_clock::now();
        for (;;)
        {
            const auto status = session->getStatus();
            if (predicate (status))
                return status;
            if (std::chrono::duration_cast<std::chrono::milliseconds> (std::chrono::steady_clock::now() - start).count() > timeoutMs)
                return status;
            std::this_thread::sleep_for (std::chrono::milliseconds (1));
        }
    }
};

void waitUntilNotBusy (const SessionFixture& fixture, int timeoutMs = 8000)
{
    fixture.waitFor ([] (const JobStatus& status) { return ! status.isBusy(); }, timeoutMs);
}

void testNormalJobCommitsAndCompletes()
{
    SessionFixture fixture;
    auto status = JobStatus {};
    auto job = fixture.startJob ("control-normal");
    CHECK (job != nullptr);
    waitUntilNotBusy (fixture);
    status = fixture.session->getStatus();
    const auto cache = fixture.session->getRenderCache();
    if (status.phase != Phase::Complete || cache == nullptr)
    {
        std::fprintf (stderr, "normal job status phase=%d message=%s errorTitle=%s detail=%s jobDir=%s\n",
                      static_cast<int> (status.phase), status.message.toRawUTF8(), status.errorTitle.toRawUTF8(),
                      status.errorDetail.toRawUTF8(), paths::jobsDir().getChildFile ("control-normal").getFullPathName().toRawUTF8());
        const auto dir = paths::jobsDir().getChildFile ("control-normal");
        if (dir.isDirectory())
            for (const auto& child : dir.findChildFiles (juce::File::findFiles | juce::File::findDirectories, false, "*"))
                std::fprintf (stderr, "  job entry: %s\n", child.getFullPathName().toRawUTF8());
    }
    CHECK (status.phase == Phase::Complete);
    CHECK (! status.cancelable);
    CHECK (cache != nullptr);
    if (cache != nullptr)
    {
        CHECK (cache->frameCount == 5224); // 4800 * 48000 / 44100 rounded by host snapshot
        CHECK (cache->stems.size() == 1);
        CHECK (cache->stems.front().sourceFile.existsAsFile());
    }
    job.reset();
}

void testCancelDuringWorkerRun()
{
    SessionFixture fixture;
    const auto previous = fixture.session->getRenderCache();
    const auto marker = fixture.root.getChildFile ("helper-started.txt");
    setEnv ("STEMLINE_FAKE_MARKER", marker.getFullPathName().toStdString());

    auto job = fixture.startJob ("control-cancel-worker");
    CHECK (job != nullptr);
    const auto started = fixture.waitFor ([] (const JobStatus& status) { return status.isBusy(); });
    CHECK (started.isBusy());
    for (int i = 0; i < 5000 && ! marker.existsAsFile(); ++i)
        std::this_thread::sleep_for (std::chrono::milliseconds (1));
    CHECK (marker.existsAsFile());
    if (marker.existsAsFile())
    {
        CHECK (job->cancel());
        CHECK (! job->cancel());
    }
    waitUntilNotBusy (fixture);
    const auto status = fixture.session->getStatus();
    CHECK (status.phase == Phase::Cancelled);
    CHECK (status.message.contains ("cancelled"));
    CHECK (! status.cancelable);
    CHECK (fixture.session->getRenderCache() == previous);
    CHECK (! paths::jobsDir().getChildFile ("control-cancel-worker").exists());
    job.reset();
    setEnv ("STEMLINE_FAKE_MARKER", {});
}

void testCancelDuringFinalLoadAndDestructorShutdown()
{
    SessionFixture fixture;
    const auto previous = fixture.session->getRenderCache();
    // 128 MiB stereo float stem: enough decode work for deterministic cancel.
    setEnv ("STEMLINE_FAKE_LARGE_FRAMES", "16000000");

    auto job = fixture.startJob ("control-cancel-load");
    CHECK (job != nullptr);
    const auto loading = fixture.waitFor ([] (const JobStatus& status)
    {
        return status.isBusy() && status.stage == "loading_results";
    });
    CHECK (loading.stage == "loading_results");
    CHECK (loading.cancelable);
    if (loading.stage == "loading_results")
        CHECK (job->cancel());
    else
    {
        std::fprintf (stderr, "never reached loading_results: phase=%d stage=%s message=%s detail=%s\n",
                      static_cast<int> (fixture.session->getStatus().phase),
                      fixture.session->getStatus().stage.toRawUTF8(),
                      fixture.session->getStatus().message.toRawUTF8(),
                      fixture.session->getStatus().errorDetail.toRawUTF8());
        job->cancel();
    }
    waitUntilNotBusy (fixture);
    const auto status = fixture.session->getStatus();
    CHECK (status.phase == Phase::Cancelled);
    CHECK (fixture.session->getRenderCache() == previous);
    const auto cancelledDir = paths::jobsDir().getChildFile ("control-cancel-load");
    CHECK (! cancelledDir.exists());
    job.reset();

    // Destructor during the same final-load window: cooperative cancel + join
    // must abort the decode promptly instead of force-killing after 12 s.
    auto doomed = fixture.startJob ("control-destroy-load");
    CHECK (doomed != nullptr);
    const auto loading2 = fixture.waitFor ([] (const JobStatus& status)
    {
        return status.isBusy() && status.stage == "loading_results";
    });
    CHECK (loading2.stage == "loading_results");
    const auto begin = std::chrono::steady_clock::now();
    doomed.reset();
    const auto closeMs = std::chrono::duration_cast<std::chrono::milliseconds> (std::chrono::steady_clock::now() - begin).count();
    std::printf ("  destructor during final load: %lld ms\n", static_cast<long long> (closeMs));
    CHECK (closeMs < 2000);
    const auto afterDestroy = fixture.session->getStatus();
    CHECK (afterDestroy.phase == Phase::Cancelled);
    CHECK (fixture.session->getRenderCache() == previous);
    CHECK (! paths::jobsDir().getChildFile ("control-destroy-load").exists());
    setEnv ("STEMLINE_FAKE_LARGE_FRAMES", {});
}

void testDestructorDuringWorkerRun()
{
    SessionFixture fixture;
    const auto previous = fixture.session->getRenderCache();
    const auto marker = fixture.root.getChildFile ("helper-destroy-started.txt");
    setEnv ("STEMLINE_FAKE_MARKER", marker.getFullPathName().toStdString());

    auto doomed = fixture.startJob ("control-destroy-worker");
    CHECK (doomed != nullptr);
    fixture.waitFor ([] (const JobStatus& status) { return status.isBusy(); });
    for (int i = 0; i < 5000 && ! marker.existsAsFile(); ++i)
        std::this_thread::sleep_for (std::chrono::milliseconds (1));
    CHECK (marker.existsAsFile());
    const auto begin = std::chrono::steady_clock::now();
    doomed.reset();
    const auto closeMs = std::chrono::duration_cast<std::chrono::milliseconds> (std::chrono::steady_clock::now() - begin).count();
    std::printf ("  destructor during worker run: %lld ms\n", static_cast<long long> (closeMs));
    CHECK (closeMs < 2000);
    CHECK (fixture.session->getStatus().phase == Phase::Cancelled);
    CHECK (fixture.session->getRenderCache() == previous);
    CHECK (! paths::jobsDir().getChildFile ("control-destroy-worker").exists());
    setEnv ("STEMLINE_FAKE_MARKER", {});
}
}

int main (int argc, char** argv)
{
    if (argc >= 2 && std::strcmp (argv[1], "--bs-job") == 0)
        return runFakeNativeJob (argc, argv);

    juce::ScopedJuceInitialiser_GUI juceInit;
    const auto exe = testExecutable();
    std::printf ("Fake helper executable: %s\n", exe.getFullPathName().toRawUTF8());
    testNormalJobCommitsAndCompletes();
    testCancelDuringWorkerRun();
    testCancelDuringFinalLoadAndDestructorShutdown();
    testDestructorDuringWorkerRun();
    if (failures == 0)
        std::printf ("All separation job control tests passed.\n");
    else
        std::fprintf (stderr, "%d separation job control check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
