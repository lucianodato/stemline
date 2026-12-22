// Native unit tests for per-model download sources, persistence and pinned
// checkpoint compatibility validation. Built only with -DSTEMLINE_BUILD_TESTS=ON.

#include "AppPaths.h"
#include "Engine/ModelManager.h"
#include "Engine/Session.h"
#include "Engine/Sha256.h"

#include <juce_events/juce_events.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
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

const ModelSourceSetting* findSource (const std::vector<ModelSourceSetting>& sources, const juce::String& id)
{
    for (const auto& source : sources)
        if (source.modelId == id)
            return &source;
    return nullptr;
}

const ModelView* findModelView (const std::vector<ModelView>& views, const juce::String& id)
{
    for (const auto& view : views)
        if (view.info.id == id)
            return &view;
    return nullptr;
}

int countLogLines (const juce::File& file, const juce::String& needle)
{
    if (! file.existsAsFile())
        return 0;
    juce::StringArray lines;
    lines.addLines (file.loadFileAsString());
    int count = 0;
    for (const auto& line : lines)
        if (line.contains (needle))
            ++count;
    return count;
}

template <typename Predicate>
bool waitUntil (Predicate&& predicate, int timeoutMs, int pollMs = 20)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds (timeoutMs);
    for (;;)
    {
        if (predicate())
            return true;
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        std::this_thread::sleep_for (std::chrono::milliseconds (pollMs));
    }
}

/** Restores environment variables changed by a conversion test, including
    STEMLINE_DATA_DIR, so each scenario sees its own disposable data root. */
class ScopedEnvironmentRestore
{
public:
    ~ScopedEnvironmentRestore()
    {
        for (const auto& entry : previousValues)
        {
            if (entry.second.isEmpty())
                unsetenv (entry.first.c_str());
            else
                setenv (entry.first.c_str(), entry.second.toRawUTF8(), 1);
        }
    }

    void set (const char* name, const juce::String& value)
    {
        if (previousValues.find (name) == previousValues.end())
            previousValues[name] = juce::SystemStats::getEnvironmentVariable (name, {});
        if (value.isEmpty())
            unsetenv (name);
        else
            setenv (name, value.toRawUTF8(), 1);
    }

private:
    std::map<std::string, juce::String> previousValues;
};

/** Fake stemline-model-convert used by the DEF-03 regression tests.

    It counts invocations, can publish atomically like the real converter, and
    in success mode stays alive until the test creates the release sentinel.
    That barrier makes the multi-instance race deterministic: the converter is
    provably running (and no native file exists yet) while every other
    instance enters its refresh/preparation path.
*/
const char* fakeConverterScript = R"SH(#!/bin/sh
# Fake stemline-model-convert used by the DEF-03 regression tests.
set -u

mode="${STEMLINE_TEST_CONVERT_MODE:-success}"
counter="${STEMLINE_TEST_CONVERT_COUNTER:?}"
started="${STEMLINE_TEST_CONVERT_STARTED:?}"
release="${STEMLINE_TEST_CONVERT_RELEASE:?}"

output=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --output)
            output="$2"
            shift 2
            ;;
        --input|--arch)
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

printf 'invocation\n' >> "$counter"

if [ -e "$output" ]; then
    printf 'stale-output-present\n' >> "$counter"
fi

if [ "$mode" = "partial-fail" ]; then
    # A broken converter that leaves a >16 byte partial file at the final
    # output path before reporting failure.
    printf 'partial-native-output-that-must-not-be-trusted' > "$output"
    printf 'stemline-model-convert error: synthetic converter failure\n' >&2
    exit 1
fi

if [ "$mode" = "fail" ]; then
    printf 'stemline-model-convert error: synthetic converter failure\n' >&2
    exit 1
fi

: > "$started"
waited=0
while [ ! -e "$release" ] && [ "$waited" -lt 400 ]; do
    sleep 0.05
    waited=$((waited + 1))
done

# Publish atomically, like the real converter: a sibling temp file is renamed
# over the final path only once every byte has been written.
tmp="$output.tmp.$$"
printf 'STEMLINE-NATIVE-WEIGHTS-fixture-0123456789-abcdefghijklmnopqrstuvwxyz' > "$tmp" || exit 1
mv -f "$tmp" "$output" || exit 1
exit 0
)SH";

bool writeFakeConverter (const juce::File& script)
{
    if (! script.getParentDirectory().createDirectory() && ! script.getParentDirectory().isDirectory())
        return false;
    if (! script.replaceWithText (juce::String::fromUTF8 (fakeConverterScript), false, false, "\n"))
        return false;
    return script.setExecutePermission (true);
}

/** Creates the pinned-size original checkpoint as a sparse file. Only its
    logical size matters to ModelManager's installation gate; the fake
    converter never reads the bytes. */
bool createSparseCheckpoint (const juce::File& file, juce::int64 size)
{
    if (! file.getParentDirectory().createDirectory() && ! file.getParentDirectory().isDirectory())
        return false;
    const int fd = ::open (file.getFullPathName().toRawUTF8(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        return false;
    const bool resized = ::ftruncate (fd, static_cast<off_t> (size)) == 0;
    ::close (fd);
    return resized;
}

/** Disposable data root, fake converter and sentinel files for one scenario. */
struct ConversionFixture
{
    ConversionFixture (const juce::String& caseName, const juce::String& mode)
    {
        root = paths::dataDir().getChildFile ("conversion-tests").getChildFile (caseName);
        script = root.getChildFile ("fake-model-convert.sh");
        counter = root.getChildFile ("converter-invocations.log");
        started = root.getChildFile ("converter-started");
        release = root.getChildFile ("converter-release");
        dataRoot = root.getChildFile ("data");
        root.createDirectory();
        setupOk = writeFakeConverter (script);

        environment.set ("STEMLINE_DATA_DIR", dataRoot.getFullPathName());
        environment.set ("STEMLINE_MODEL_CONVERTER", script.getFullPathName());
        environment.set ("STEMLINE_TEST_CONVERT_MODE", mode);
        environment.set ("STEMLINE_TEST_CONVERT_COUNTER", counter.getFullPathName());
        environment.set ("STEMLINE_TEST_CONVERT_STARTED", started.getFullPathName());
        environment.set ("STEMLINE_TEST_CONVERT_RELEASE", release.getFullPathName());
    }

    juce::File conversionLog() const
    {
        return paths::logsDir().getChildFile ("model-conversion.log");
    }

    juce::File nativeFor (const ModelInfo& info) const
    {
        return paths::modelDir (info.id).getChildFile ("native.safetensors");
    }

    ScopedEnvironmentRestore environment;
    juce::File root;
    juce::File script;
    juce::File counter;
    juce::File started;
    juce::File release;
    juce::File dataRoot;
    bool setupOk = false;
};

const ModelInfo* prepareSparseOriginal (const juce::String& modelId)
{
    const auto* info = ModelCatalog::find (modelId);
    CHECK (info != nullptr);
    if (info == nullptr)
        return nullptr;
    const auto original = paths::modelDir (info->id).getChildFile (info->weightFilename);
    CHECK (createSparseCheckpoint (original, info->weightSizeBytes));
    CHECK (original.existsAsFile());
    CHECK (original.getSize() == info->weightSizeBytes);
    // Real installs self-heal the bundled config; the tests no longer go
    // through Session::getModelViews(), so provide it alongside the original
    // for ModelManager::isInstalled()'s config check.
    const auto config = paths::modelDir (info->id).getChildFile ("config.yaml");
    CHECK (config.replaceWithText ("dummy: true\n"));
    return info;
}

void testSourceUrlValidation()
{
    CHECK (ModelManager::isValidModelSourceUrl ("https://mirror.example.com/weights/model.ckpt?token=abc"));
    CHECK (ModelManager::isValidModelSourceUrl ("http://127.0.0.1:8080/models/model.ckpt"));
    CHECK (ModelManager::isValidModelSourceUrl ("  HTTPS://Example.COM/a/b.th  "));
    CHECK (ModelManager::isValidModelSourceUrl ("https://example.com"));
    CHECK (ModelManager::isValidModelSourceUrl ("https://user:pass@example.com:8443/model?x=1&y=2#part"));
    CHECK (ModelManager::isValidModelSourceUrl ("http://[::1]:9000/model.ckpt"));
    CHECK (ModelManager::isValidModelSourceUrl ("https://example.com/WEIGHTS/Model.CKPT"));
    for (const auto& model : ModelCatalog::all())
        CHECK (ModelManager::isValidModelSourceUrl (model.weightUrl));

    CHECK (! ModelManager::isValidModelSourceUrl (""));
    CHECK (! ModelManager::isValidModelSourceUrl ("   "));
    CHECK (! ModelManager::isValidModelSourceUrl ("ftp://example.com/model.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("file:///tmp/model.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("javascript:alert(1)"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https:///model.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("not a url"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://example.com/has space/model.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://example.com/model\n.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://example.com:99999/model.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://example.com:0/model.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://example.com:/model.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://example.com:abc/model.ckpt"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://.example.com/model"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://example..com/model"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https://example.com./model"));
    CHECK (! ModelManager::isValidModelSourceUrl ("https:///"));

    juce::String reason;
    CHECK (! ModelManager::isValidModelSourceUrl ("ftp://example.com/model", &reason));
    CHECK (reason.containsIgnoreCase ("http"));
    CHECK (ModelManager::normaliseModelSourceUrl ("  HTTPS://Mirror.Example.COM/Path  ")
           == "https://Mirror.Example.COM/Path");
}

void testPinnedCheckpointValidation()
{
    const juce::String payload = "stemline-model-compatibility-fixture-0123456789";
    ModelInfo info;
    info.id = "tiny-test";
    info.name = "Tiny Test";
    info.weightSizeBytes = static_cast<juce::int64> (payload.getNumBytesAsUTF8());
    info.weightSha256 = sha256OfBytes (payload.toRawUTF8(), payload.getNumBytesAsUTF8());

    const auto file = paths::dataDir().getChildFile ("validation/tiny.model");
    file.getParentDirectory().createDirectory();
    file.replaceWithText (payload, false, false, "\n");

    file.replaceWithData (payload.toRawUTF8(), payload.getNumBytesAsUTF8());
    CHECK (file.getSize() == info.weightSizeBytes);

    const auto valid = ModelManager::validateWeightFile (file, info);
    CHECK (valid.valid);
    CHECK (valid.error.isEmpty());
    CHECK (valid.actualSizeBytes == info.weightSizeBytes);
    CHECK (valid.actualSha256.equalsIgnoreCase (info.weightSha256));

    // Same size, different content: a corrupted or merely similar checkpoint.
    const auto corruptedPayload = "X" + payload.substring (1);
    file.replaceWithData (corruptedPayload.toRawUTF8(), corruptedPayload.getNumBytesAsUTF8());
    const auto corrupted = ModelManager::validateWeightFile (file, info);
    CHECK (! corrupted.valid);
    CHECK (corrupted.error.containsIgnoreCase ("SHA-256"));
    CHECK (corrupted.error.containsIgnoreCase ("compatibility"));
    CHECK (corrupted.error.containsIgnoreCase ("corrupted"));
    CHECK (corrupted.error.containsIgnoreCase ("different model"));
    CHECK (corrupted.actualSizeBytes == info.weightSizeBytes);
    CHECK (corrupted.actualSha256.isNotEmpty());
    CHECK (corrupted.actualSha256 != info.weightSha256);

    // Truncated / incomplete response.
    const auto truncatedPayload = payload.substring (0, payload.length() - 5);
    file.replaceWithData (truncatedPayload.toRawUTF8(), truncatedPayload.getNumBytesAsUTF8());
    const auto truncated = ModelManager::validateWeightFile (file, info);
    CHECK (! truncated.valid);
    CHECK (truncated.error.containsIgnoreCase ("pinned"));
    CHECK (truncated.error.containsIgnoreCase ("expected"));
    CHECK (truncated.actualSizeBytes < info.weightSizeBytes);

    // A different checkpoint format/length is rejected before hashing.
    const auto wrongLength = payload + "extra bytes";
    file.replaceWithData (wrongLength.toRawUTF8(), wrongLength.getNumBytesAsUTF8());
    const auto wrong = ModelManager::validateWeightFile (file, info);
    CHECK (! wrong.valid);
    CHECK (wrong.actualSizeBytes > info.weightSizeBytes);

    file.deleteFile();
    const auto missing = ModelManager::validateWeightFile (file, info);
    CHECK (! missing.valid);
    CHECK (missing.error.containsIgnoreCase ("missing"));
    file.getParentDirectory().deleteRecursively();
}

void testSourceSettingsPersistenceAndAtomicity()
{
    const auto data = paths::dataDir();
    const auto file = data.getChildFile ("model-sources.json");
    file.deleteFile();

    const auto& models = ModelCatalog::all();
    const auto* ht = ModelCatalog::find ("htdemucs-4");
    const auto* scnet = ModelCatalog::find ("scnet-small");
    CHECK (ht != nullptr && scnet != nullptr);
    if (ht == nullptr || scnet == nullptr)
        return;

    ModelManager manager;
    auto sources = manager.getModelSources();
    CHECK (sources.size() == models.size());
    for (const auto& info : models)
    {
        const auto* source = findSource (sources, info.id);
        CHECK (source != nullptr);
        if (source != nullptr)
        {
            CHECK (! source->custom);
            CHECK (source->effectiveUrl == info.weightUrl);
            CHECK (source->defaultUrl == info.weightUrl);
            CHECK (source->modelName == info.name);
        }
    }

    const juce::String mirror = "https://mirror.example.com/demucs/955717e8-8726e21a.th?token=abc";
    juce::String error;
    CHECK (manager.setModelSourceUrl ("htdemucs-4", "  " + mirror + "  ", &error));
    CHECK (error.isEmpty());
    CHECK (file.existsAsFile());
    CHECK (file.loadFileAsString().contains(mirror));
    CHECK (file.loadFileAsString().contains("htdemucs-4"));

    sources = manager.getModelSources();
    const auto* htSource = findSource (sources, "htdemucs-4");
    CHECK (htSource != nullptr && htSource->custom && htSource->effectiveUrl == mirror);
    const auto* scnetSource = findSource (sources, "scnet-small");
    CHECK (scnetSource != nullptr && ! scnetSource->custom && scnetSource->effectiveUrl == scnet->weightUrl);
    CHECK (manager.sourceUrlFor (*ht) == mirror);
    CHECK (manager.hasCustomSource (*ht));
    CHECK (! manager.hasCustomSource (*scnet));

    // A fresh manager reads the persisted override.
    ModelManager reloaded;
    const auto reloadedSources = reloaded.getModelSources();
    const auto* reloadedHt = findSource (reloadedSources, "htdemucs-4");
    CHECK (reloadedHt != nullptr && reloadedHt->custom && reloadedHt->effectiveUrl == mirror);
    CHECK (reloaded.sourceUrlFor (*ht) == mirror);

    // Invalid URLs are rejected without changing the saved setting.
    error.clear();
    CHECK (! manager.setModelSourceUrl ("htdemucs-4", "ftp://mirror.example.com/demucs.th", &error));
    CHECK (error.containsIgnoreCase ("http"));
    CHECK (manager.sourceUrlFor (*ht) == mirror);
    error.clear();
    CHECK (! manager.setModelSourceUrl ("htdemucs-4", "https://example.com/not a url", &error));
    CHECK (error.isNotEmpty());
    CHECK (manager.sourceUrlFor (*ht) == mirror);
    error.clear();
    CHECK (! manager.setModelSourceUrl ("no-such-model", "https://example.com/model", &error));
    CHECK (error.containsIgnoreCase ("unknown"));
    CHECK (manager.sourceUrlFor (*ht) == mirror);

    // Batch update is atomic: one bad URL leaves every override untouched.
    error.clear();
    CHECK (! manager.setModelSources ({ { "scnet-small", "https://mirror.example.com/scnet.ckpt" },
                                         { "htdemucs-4", "http://bad host/model.ckpt" } }, &error));
    CHECK (error.isNotEmpty());
    CHECK (manager.sourceUrlFor (*ht) == mirror);
    CHECK (! manager.hasCustomSource (*scnet));

    // Valid batch applies multiple edits and clears with an empty URL.
    const juce::String mirror2 = "https://other.example.com/models/demucs.th";
    error.clear();
    CHECK (manager.setModelSources ({ { "htdemucs-4", mirror2 },
                                      { "scnet-small", "https://other.example.com/models/scnet.ckpt" } }, &error));
    CHECK (error.isEmpty());
    CHECK (manager.sourceUrlFor (*ht) == mirror2);
    CHECK (manager.hasCustomSource (*scnet));

    // Setting the exact default removes the override rather than storing it.
    CHECK (manager.setModelSourceUrl ("htdemucs-4", ht->weightUrl, &error));
    CHECK (! manager.hasCustomSource (*ht));
    CHECK (manager.sourceUrlFor (*ht) == ht->weightUrl);
    const auto afterDefaultSource = manager.getModelSources();
    const auto* defaultedHt = findSource (afterDefaultSource, "htdemucs-4");
    CHECK (defaultedHt != nullptr && ! defaultedHt->custom && defaultedHt->effectiveUrl == ht->weightUrl);

    // Session forwards the same API and resets persist.
    Session session;
    session.initialise();
    CHECK (session.setModelSourceUrl ("bs-roformer-4", "https://mirror.example.com/bs4.ckpt", &error));
    Session restored;
    restored.initialise();
    CHECK (restored.getModelSources().size() == models.size());
    const auto restoredSources = restored.getModelSources();
    const auto* restoredBs = findSource (restoredSources, "bs-roformer-4");
    CHECK (restoredBs != nullptr && restoredBs->custom
           && restoredBs->effectiveUrl == "https://mirror.example.com/bs4.ckpt");
    CHECK (restored.resetModelSourceUrl ("bs-roformer-4", &error));
    const auto resetSources = restored.getModelSources();
    const auto* resetBs = findSource (resetSources, "bs-roformer-4");
    CHECK (resetBs != nullptr && ! resetBs->custom);
    CHECK (restored.resetAllModelSources (&error));
    for (const auto& setting : restored.getModelSources())
        CHECK (! setting.custom && setting.effectiveUrl == setting.defaultUrl);
    ModelManager clearedManager;
    for (const auto& setting : clearedManager.getModelSources())
        CHECK (! setting.custom && setting.effectiveUrl == setting.defaultUrl);
}

void testCorruptSettingsFallBackToDefaults()
{
    const auto file = paths::dataDir().getChildFile ("model-sources.json");
    file.replaceWithText ("{ this is not valid json");
    {
        ModelManager manager;
        for (const auto& setting : manager.getModelSources())
            CHECK (! setting.custom && setting.effectiveUrl == setting.defaultUrl);
    }
    file.replaceWithText ("{\"schema\": 2, \"sources\": {\"htdemucs-4\": \"https://mirror.example.com/th\"}}");
    {
        ModelManager manager;
        for (const auto& setting : manager.getModelSources())
            CHECK (! setting.custom && setting.effectiveUrl == setting.defaultUrl);
    }
    file.replaceWithText ("{\"schema\": 1, \"sources\": {\"htdemucs-4\": \"ftp://bad\", \"scnet-small\": \"https://mirror.example.com/scnet.ckpt\"}}");
    {
        ModelManager manager;
        const auto sources = manager.getModelSources();
        const auto* ht = findSource (sources, "htdemucs-4");
        const auto* scnet = findSource (sources, "scnet-small");
        CHECK (ht != nullptr && ! ht->custom);
        CHECK (scnet != nullptr && scnet->custom
               && scnet->effectiveUrl == "https://mirror.example.com/scnet.ckpt");
    }
}

// DEF-03: several open plug-in instances observe a newly verified original
// checkpoint at the same time. Conversion must be serialized across processes
// so exactly one converter runs, every other instance reuses the published
// native.safetensors, and no instance records a misleading FAILED entry.
void testConcurrentConversionSerializesAcrossInstances()
{
    ConversionFixture fixture ("concurrent", "success");
    CHECK (fixture.setupOk);
    const auto* info = prepareSparseOriginal ("scnet-small");
    if (info == nullptr)
        return;
    const auto native = fixture.nativeFor (*info);
    const auto log = fixture.conversionLog();

    constexpr int instanceCount = 4;
    std::vector<std::unique_ptr<ModelManager>> managers;
    for (int i = 0; i < instanceCount; ++i)
        managers.push_back (std::make_unique<ModelManager>());

    // Start every instance's refresh together. The fake converter stays alive
    // on the release sentinel, so none of the instances can observe a finished
    // native file while the others enter the preparation path.
    std::atomic<int> ready { 0 };
    std::atomic<int> go { 0 };
    std::vector<std::thread> refreshers;
    for (int i = 0; i < instanceCount; ++i)
    {
        refreshers.emplace_back ([&, i]
        {
            ready.fetch_add (1);
            while (go.load() == 0)
                std::this_thread::yield();
            managers[static_cast<size_t> (i)]->refresh();
        });
    }
    while (ready.load() < instanceCount)
        std::this_thread::sleep_for (std::chrono::milliseconds (1));
    go.store (1);
    for (auto& thread : refreshers)
        thread.join();

    // The single converter is running and held open. Everyone else is waiting
    // for the lock: one START, one invocation, no native output yet.
    CHECK (waitUntil ([&] { return fixture.started.existsAsFile(); }, 5000));
    CHECK (! native.existsAsFile());
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);
    CHECK (countLogLines (log, "FAILED scnet-small") == 0);
    for (const auto& manager : managers)
    {
        const auto views = manager->getSnapshot();
        const auto* view = findModelView (views, info->id);
        CHECK (view != nullptr && view->preparing && ! view->installed);
    }

    // Let the one real converter publish its native file. The other instances
    // must reuse it under the lock instead of deleting it, launching another
    // converter or logging a failure.
    CHECK (fixture.release.replaceWithText ("release"));
    CHECK (waitUntil ([&]
    {
        for (const auto& manager : managers)
        {
            const auto views = manager->getSnapshot();
            const auto* view = findModelView (views, info->id);
            if (view == nullptr || ! view->installed || view->preparing || view->downloading || view->verifying)
                return false;
        }
        return true;
    }, 10000));
    CHECK (waitUntil ([&] { return countLogLines (log, "REUSED scnet-small") == instanceCount - 1; }, 5000));

    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);
    CHECK (countLogLines (log, "EXIT scnet-small") == 1);
    CHECK (countLogLines (log, "cancelled=true") == 0);
    CHECK (countLogLines (log, "FAILED scnet-small") == 0);
    CHECK (countLogLines (log, "REUSED scnet-small") == instanceCount - 1);
    CHECK (native.existsAsFile());
    CHECK (native.getSize() > 16);
    CHECK (native.loadFileAsString().contains ("STEMLINE-NATIVE-WEIGHTS-fixture"));
    CHECK (! native.loadFileAsString().contains ("partial-native-output"));

    for (const auto& manager : managers)
    {
        CHECK (manager->isInstalled (info->id));
        const auto views = manager->getSnapshot();
        const auto* view = findModelView (views, info->id);
        CHECK (view != nullptr && view->installed && ! view->preparing && ! view->downloading && ! view->verifying);
        if (view != nullptr)
        {
            CHECK (view->progress == 1.0);
            CHECK (view->message.isEmpty());
        }
    }

    // Refreshing already-installed instances (and opening another instance
    // later) is a pure read: no second launch and no extra conversion lines.
    for (int round = 0; round < 3; ++round)
        for (const auto& manager : managers)
            manager->refresh();
    ModelManager lateInstance;
    lateInstance.refresh();
    CHECK (lateInstance.isInstalled (info->id));
    std::this_thread::sleep_for (std::chrono::milliseconds (150));
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);
    CHECK (countLogLines (log, "EXIT scnet-small") == 1);
    CHECK (countLogLines (log, "FAILED scnet-small") == 0);
    CHECK (countLogLines (log, "REUSED scnet-small") == instanceCount - 1);
}

// A fresh manager that arrives one at a time must also launch the converter
// once, then treat every later refresh as an already-installed read.
void testSequentialConversionIsIdempotent()
{
    ConversionFixture fixture ("sequential", "success");
    CHECK (fixture.setupOk);
    // No barrier needed here: let the converter finish as soon as it starts.
    CHECK (fixture.release.replaceWithText ("release"));
    const auto* info = prepareSparseOriginal ("scnet-small");
    if (info == nullptr)
        return;
    const auto native = fixture.nativeFor (*info);
    const auto log = fixture.conversionLog();

    // Stale partial output left by an earlier attempt must be removed by the
    // lock owner before the converter publishes the complete native file.
    CHECK (native.getParentDirectory().createDirectory());
    CHECK (native.replaceWithText ("stale"));
    CHECK (native.existsAsFile() && native.getSize() <= 16);

    {
        ModelManager first;
        first.refresh();
        CHECK (waitUntil ([&]
        {
            const auto views = first.getSnapshot();
            const auto* view = findModelView (views, info->id);
            return view != nullptr && view->installed && ! view->preparing;
        }, 5000));
        CHECK (first.isInstalled (info->id));
    }
    CHECK (fixture.started.existsAsFile());
    CHECK (native.existsAsFile() && native.getSize() > 16);
    CHECK (native.loadFileAsString().contains ("STEMLINE-NATIVE-WEIGHTS-fixture"));
    CHECK (! native.loadFileAsString().contains ("stale"));
    CHECK (countLogLines (fixture.counter, "stale-output-present") == 0);
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);

    for (int round = 0; round < 3; ++round)
    {
        ModelManager later;
        later.refresh();
        later.refresh();
        CHECK (later.isInstalled (info->id));
        const auto views = later.getSnapshot();
        const auto* view = findModelView (views, info->id);
        CHECK (view != nullptr && view->installed && ! view->preparing);
    }
    std::this_thread::sleep_for (std::chrono::milliseconds (150));
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);
    CHECK (countLogLines (log, "EXIT scnet-small") == 1);
    CHECK (countLogLines (log, "FAILED scnet-small") == 0);
    CHECK (countLogLines (log, "REUSED scnet-small") == 0);
    CHECK (native.existsAsFile() && native.getSize() > 16);
}

// The lock must not swallow real errors. A converter that exits non-zero with
// diagnostics still produces Failed state and a FAILED log entry, and any
// >16-byte partial output it leaves is removed under the lock instead of being
// promoted to Installed by this or another instance.
void testGenuineConverterFailureStillSurfaces()
{
    ConversionFixture fixture ("failure", "partial-fail");
    CHECK (fixture.setupOk);
    const auto* info = prepareSparseOriginal ("scnet-small");
    if (info == nullptr)
        return;
    const auto native = fixture.nativeFor (*info);
    const auto log = fixture.conversionLog();

    ModelManager first;
    first.refresh();
    CHECK (waitUntil ([&]
    {
        const auto views = first.getSnapshot();
        const auto* view = findModelView (views, info->id);
        return view != nullptr && ! view->preparing && ! view->installed
            && view->message.contains ("Could not prepare native weights");
    }, 5000));
    CHECK (! first.isInstalled (info->id));
    CHECK (! native.existsAsFile());
    {
        const auto views = first.getSnapshot();
        const auto* view = findModelView (views, info->id);
        CHECK (view != nullptr && view->message.contains ("synthetic converter failure"));
    }
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);
    CHECK (countLogLines (log, "EXIT scnet-small") == 1);
    CHECK (countLogLines (log, "code=1") == 1);
    CHECK (countLogLines (log, "cancelled=false") == 1);
    CHECK (countLogLines (log, "FAILED scnet-small") == 1);
    CHECK (countLogLines (log, "synthetic converter failure") == 2);
    CHECK (countLogLines (log, "REUSED scnet-small") == 0);

    // A later instance sees no healthy native output, retries, and surfaces
    // the same genuine failure rather than mistaking a partial for installed.
    ModelManager second;
    second.refresh();
    CHECK (waitUntil ([&]
    {
        const auto views = second.getSnapshot();
        const auto* view = findModelView (views, info->id);
        return view != nullptr && ! view->preparing && ! view->installed
            && view->message.contains ("Could not prepare native weights");
    }, 5000));
    CHECK (! second.isInstalled (info->id));
    CHECK (! native.existsAsFile());
    CHECK (countLogLines (fixture.counter, "invocation") == 2);
    CHECK (countLogLines (log, "START scnet-small") == 2);
    CHECK (countLogLines (log, "EXIT scnet-small") == 2);
    CHECK (countLogLines (log, "FAILED scnet-small") == 2);
    CHECK (countLogLines (log, "REUSED scnet-small") == 0);
}

// A waiter blocked on another instance's conversion must release its thread
// promptly when its ModelManager is destroyed, without touching the owner's
// in-flight conversion or logging a failure.
void testWaitingInstanceDestructorDoesNotStick()
{
    ConversionFixture fixture ("destroy-waiter", "success");
    CHECK (fixture.setupOk);
    const auto* info = prepareSparseOriginal ("scnet-small");
    if (info == nullptr)
        return;
    const auto native = fixture.nativeFor (*info);
    const auto log = fixture.conversionLog();

    ModelManager owner;
    owner.refresh();
    CHECK (waitUntil ([&] { return fixture.started.existsAsFile(); }, 5000));
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);

    auto waiter = std::make_unique<ModelManager>();
    waiter->refresh();
    {
        const auto views = waiter->getSnapshot();
        const auto* view = findModelView (views, info->id);
        CHECK (view != nullptr && view->preparing && ! view->installed);
    }
    // Give the waiter's worker time to enter the flock polling loop.
    std::this_thread::sleep_for (std::chrono::milliseconds (100));
    CHECK (fixture.started.existsAsFile());
    CHECK (! native.existsAsFile());
    CHECK (countLogLines (fixture.counter, "invocation") == 1);

    const auto destructStarted = std::chrono::steady_clock::now();
    waiter.reset();
    const auto destructMs = std::chrono::duration_cast<std::chrono::milliseconds> (
                                std::chrono::steady_clock::now() - destructStarted).count();
    CHECK (destructMs < 2000);

    // The owner's converter is still running and untouched by the waiter's
    // shutdown; the waiter neither launched a converter nor logged FAILED.
    CHECK (fixture.started.existsAsFile());
    CHECK (! native.existsAsFile());
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);
    CHECK (countLogLines (log, "FAILED scnet-small") == 0);
    CHECK (countLogLines (log, "REUSED scnet-small") == 0);

    CHECK (fixture.release.replaceWithText ("release"));
    CHECK (waitUntil ([&]
    {
        const auto views = owner.getSnapshot();
        const auto* view = findModelView (views, info->id);
        return view != nullptr && view->installed;
    }, 5000));
    CHECK (owner.isInstalled (info->id));
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);
    CHECK (countLogLines (log, "EXIT scnet-small") == 1);
    CHECK (countLogLines (log, "FAILED scnet-small") == 0);
    CHECK (countLogLines (log, "REUSED scnet-small") == 0);
}

// Removing a model from the lock-owning instance cancels its converter, joins
// the worker promptly, removes the model directory and does not record a
// spurious FAILED entry. The persistent lock file survives so later instances
// keep locking the same inode.
void testRemovingLockOwnerCancelsCleanly()
{
    ConversionFixture fixture ("remove-owner", "success");
    CHECK (fixture.setupOk);
    const auto* info = prepareSparseOriginal ("scnet-small");
    if (info == nullptr)
        return;
    const auto native = fixture.nativeFor (*info);
    const auto log = fixture.conversionLog();

    ModelManager owner;
    owner.refresh();
    CHECK (waitUntil ([&] { return fixture.started.existsAsFile(); }, 5000));
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);

    const auto removeStarted = std::chrono::steady_clock::now();
    owner.remove (info->id);
    const auto removeMs = std::chrono::duration_cast<std::chrono::milliseconds> (
                              std::chrono::steady_clock::now() - removeStarted).count();
    CHECK (removeMs < 3000);
    CHECK (! paths::modelDir (info->id).exists());
    CHECK (! native.existsAsFile());
    {
        const auto views = owner.getSnapshot();
        const auto* view = findModelView (views, info->id);
        CHECK (view != nullptr && ! view->installed && ! view->preparing && ! view->downloading);
    }
    CHECK (countLogLines (fixture.counter, "invocation") == 1);
    CHECK (countLogLines (log, "START scnet-small") == 1);
    CHECK (countLogLines (log, "EXIT scnet-small") == 1);
    CHECK (countLogLines (log, "cancelled=true") == 1);
    CHECK (countLogLines (log, "FAILED scnet-small") == 0);
    CHECK (paths::modelsDir().getChildFile (".locks").getChildFile ("scnet-small.lock").existsAsFile());
}
} // namespace

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInit;
    const auto tempRoot = juce::File::getSpecialLocation (juce::File::tempDirectory)
                              .getChildFile ("stemline-model-sources-tests-" + juce::Uuid().toString());
    tempRoot.createDirectory();
    setenv ("STEMLINE_DATA_DIR", tempRoot.getFullPathName().toRawUTF8(), 1);

    testSourceUrlValidation();
    testPinnedCheckpointValidation();
    testSourceSettingsPersistenceAndAtomicity();
    testCorruptSettingsFallBackToDefaults();
    testConcurrentConversionSerializesAcrossInstances();
    testSequentialConversionIsIdempotent();
    testGenuineConverterFailureStillSurfaces();
    testWaitingInstanceDestructorDoesNotStick();
    testRemovingLockOwnerCancelsCleanly();

    tempRoot.deleteRecursively();
    unsetenv ("STEMLINE_DATA_DIR");

    if (failures == 0)
        std::printf ("All model source and compatibility tests passed.\n");
    else
        std::fprintf (stderr, "%d model source check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
