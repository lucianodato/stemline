#include "Engine/ModelManager.h"

#include "AppPaths.h"
#include "Engine/Sha256.h"
#include "JsonUtils.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace stemline
{
namespace
{
    enum class Phase { Missing, Downloading, Verifying, Preparing, Installed, Failed };

    struct State
    {
        Phase phase = Phase::Missing;
        juce::int64 downloaded = 0;
        juce::int64 total = 0;
        double prepareProgress = 0.0;
        juce::String message;
        juce::String sourceUrl;
    };

    /** Result of trying to take the cross-process native-conversion lock. */
    struct ConversionLock
    {
        int fd = -1;
        bool cancelled = false;
        juce::String error;
    };

    /** Releases a conversion flock by closing its descriptor. The lock file
        itself stays on disk: unlinking a flock()ed file would let a new process
        create and lock a different inode at the same path while an existing
        holder or waiter still refers to the old one. */
    struct ScopedConversionLock
    {
        explicit ScopedConversionLock (int fileDescriptor) : fd (fileDescriptor) {}
        ~ScopedConversionLock()
        {
            if (fd >= 0)
            {
                ::flock (fd, LOCK_UN);
                ::close (fd);
            }
        }
        ScopedConversionLock (const ScopedConversionLock&) = delete;
        ScopedConversionLock& operator= (const ScopedConversionLock&) = delete;
        int fd = -1;
    };

}

struct ModelManager::Impl final : private juce::URL::DownloadTaskListener
{
    mutable std::mutex lock;
    std::map<juce::String, State> states;
    std::map<juce::String, std::unique_ptr<juce::URL::DownloadTask>> tasks;
    std::map<juce::String, std::thread> conversionWorkers;
    std::map<juce::String, std::shared_ptr<std::atomic<bool>>> conversionCancel;
    // Converter processes currently running, published by their worker while
    // it is blocked draining their output. Guarded by `lock`.
    std::map<juce::String, juce::ChildProcess*> activeProcesses;
    std::atomic<bool> shuttingDown { false };
    mutable std::mutex logLock;
    mutable std::mutex sourceLock;
    std::map<juce::String, juce::String> sourceOverrides;

    Impl()
    {
        loadSources();
    }

    ~Impl()
    {
        shuttingDown.store (true);
        std::map<juce::String, std::thread> workers;
        {
            std::lock_guard<std::mutex> guard (lock);
            for (auto& [key, flag] : conversionCancel)
                cancelWorkerLocked (key, flag);
            workers.swap (conversionWorkers);
        }
        for (auto& [key, worker] : workers)
            if (worker.joinable())
                worker.join();
    }

    static juce::String keyFor (const juce::String& id)
    {
        return id.toLowerCase();
    }

    juce::File weightsFileFor (const ModelInfo& info) const
    {
        return paths::modelDir (info.id).getChildFile (info.weightFilename);
    }

    juce::File configFileFor (const ModelInfo& info) const
    {
        return paths::modelDir (info.id).getChildFile ("config.yaml");
    }

    juce::File partFileFor (const ModelInfo& info) const
    {
        return paths::modelDir (info.id).getChildFile (info.weightFilename + ".part");
    }

    juce::File nativeFileFor (const ModelInfo& info) const
    {
        return paths::modelDir (info.id).getChildFile ("native.safetensors");
    }

    juce::File converterFile() const
    {
        const auto fromEnv = juce::SystemStats::getEnvironmentVariable ("STEMLINE_MODEL_CONVERTER", {}).trim();
        if (fromEnv.isNotEmpty())
            return juce::File (fromEnv);
        return paths::nativeHelper().getSiblingFile ("stemline-model-convert");
    }

    bool nativeReady (const ModelInfo& info) const
    {
        const auto native = nativeFileFor (info);
        return native.existsAsFile() && native.getSize() > 16;
    }

    /** Persistent per-model conversion lock file.

        It deliberately lives beside (not inside) the per-model directory:
        remove() deletes that directory recursively, and unlinking a lock file
        while another process is holding or waiting on its flock would split
        the lock across two inodes and let a second converter start. The
        models/.locks directory stays private to ModelManager.
    */
    juce::File conversionLockFileFor (const ModelInfo& info) const
    {
        return paths::modelsDir().getChildFile (".locks").getChildFile (keyFor (info.id) + ".lock");
    }

    /** Takes the exclusive flock for one model, polling so a waiting worker
        still reacts promptly to cancellation, model removal and shutdown. */
    ConversionLock acquireConversionLock (const ModelInfo& info, const std::shared_ptr<std::atomic<bool>>& cancellation)
    {
        ConversionLock result;
        const auto lockFile = conversionLockFileFor (info);
        const auto lockDirectory = lockFile.getParentDirectory();
        if (! lockDirectory.createDirectory() && ! lockDirectory.isDirectory())
        {
            result.error = "could not create " + lockDirectory.getFullPathName();
            return result;
        }
        const int fd = ::open (lockFile.getFullPathName().toRawUTF8(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0)
        {
            const int error = errno;
            result.error = "could not open " + lockFile.getFullPathName() + ": " + juce::String (std::strerror (error));
            return result;
        }
        for (;;)
        {
            if (shuttingDown.load() || cancellation->load())
            {
                ::close (fd);
                result.cancelled = true;
                return result;
            }
            if (::flock (fd, LOCK_EX | LOCK_NB) == 0)
            {
                result.fd = fd;
                return result;
            }
            const int error = errno;
            if (error == EINTR)
                continue;
            if (error != EWOULDBLOCK && error != EAGAIN)
            {
                ::close (fd);
                result.error = "could not lock " + lockFile.getFullPathName() + ": " + juce::String (std::strerror (error));
                return result;
            }
            // Another instance owns the conversion. Sleep briefly and retry
            // instead of blocking indefinitely on its converter process.
            std::this_thread::sleep_for (std::chrono::milliseconds (20));
        }
    }

    void logConversion (const juce::String& line) const
    {
        std::lock_guard<std::mutex> guard (logLock);
        const auto file = paths::logsDir().getChildFile ("model-conversion.log");
        file.getParentDirectory().createDirectory();
        file.appendText (juce::Time::getCurrentTime().toISO8601 (true) + "  " + line + "\n");
    }

    void logDownload (const juce::String& line) const
    {
        std::lock_guard<std::mutex> guard (logLock);
        const auto file = paths::logsDir().getChildFile ("model-downloads.log");
        file.getParentDirectory().createDirectory();
        file.appendText (juce::Time::getCurrentTime().toISO8601 (true) + "  " + line + "\n");
    }

    juce::File sourcesFile() const
    {
        return paths::dataDir().getChildFile ("model-sources.json");
    }

    static juce::String sourceForLog (const juce::String& sourceUrl)
    {
        const juce::URL url (sourceUrl);
        const auto scheme = url.getScheme().toLowerCase();
        const auto domain = url.getDomain();
        if (scheme.isNotEmpty() && domain.isNotEmpty())
            return url.getOrigin() + "/" + url.getSubPath (false);
        return scheme.isNotEmpty() ? scheme + "://..." : juce::String ("(none)");
    }

    void loadSources()
    {
        std::lock_guard<std::mutex> guard (sourceLock);
        sourceOverrides.clear();
        const auto file = sourcesFile();
        if (! file.existsAsFile())
            return;
        const auto parsed = juce::JSON::parse (file.loadFileAsString());
        const auto* root = parsed.getDynamicObject();
        if (root == nullptr || static_cast<int> (json::prop (*root, "schema", 0)) != 1)
            return;
        const auto* map = root->getProperty ("sources").getDynamicObject();
        if (map == nullptr)
            return;
        for (const auto& info : ModelCatalog::all())
        {
            const auto value = map->getProperty (info.id);
            if (! value.isString())
                continue;
            const auto url = ModelManager::normaliseModelSourceUrl (value.toString());
            if (url.isEmpty() || url == ModelManager::normaliseModelSourceUrl (info.weightUrl))
                continue;
            if (ModelManager::isValidModelSourceUrl (url))
                sourceOverrides[keyFor (info.id)] = url;
        }
    }

    bool persistSourcesLocked (const std::map<juce::String, juce::String>& overrides, juce::String* error) const
    {
        const auto file = sourcesFile();
        if (! file.getParentDirectory().createDirectory())
        {
            if (error != nullptr)
                *error = "Could not create " + file.getParentDirectory().getFullPathName();
            return false;
        }
        auto* root = new juce::DynamicObject();
        root->setProperty ("schema", 1);
        auto* sources = new juce::DynamicObject();
        for (const auto& info : ModelCatalog::all())
        {
            const auto found = overrides.find (keyFor (info.id));
            if (found != overrides.end() && found->second.isNotEmpty())
                sources->setProperty (info.id, found->second);
        }
        root->setProperty ("sources", juce::var (sources));
        const auto contents = juce::JSON::toString (juce::var (root), true) + "\n";
        auto temp = file.getSiblingFile (file.getFileName() + ".tmp");
        if (! temp.replaceWithText (contents))
        {
            temp.deleteFile();
            if (error != nullptr)
                *error = "Could not write " + temp.getFullPathName();
            return false;
        }
        if (! temp.moveFileTo (file))
        {
            temp.deleteFile();
            if (error != nullptr)
                *error = "Could not save " + file.getFullPathName();
            return false;
        }
        return true;
    }

    juce::String effectiveSourceUrlFor (const ModelInfo& info) const
    {
        std::lock_guard<std::mutex> guard (sourceLock);
        const auto found = sourceOverrides.find (keyFor (info.id));
        if (found != sourceOverrides.end() && found->second.isNotEmpty())
            return found->second;
        return info.weightUrl;
    }

    bool hasCustomSourceFor (const ModelInfo& info) const
    {
        std::lock_guard<std::mutex> guard (sourceLock);
        const auto found = sourceOverrides.find (keyFor (info.id));
        return found != sourceOverrides.end() && found->second.isNotEmpty();
    }

    State stateFor (const ModelInfo& info) const
    {
        const auto found = states.find (keyFor (info.id));
        if (found == states.end())
            return {};
        return found->second;
    }

    void setState (const juce::String& id, const State& state)
    {
        std::lock_guard<std::mutex> guard (lock);
        states[keyFor (id)] = state;
    }

    void markInstalled (const ModelInfo& info)
    {
        State ready;
        ready.phase = Phase::Installed;
        ready.downloaded = info.weightSizeBytes;
        ready.total = info.weightSizeBytes;
        ready.prepareProgress = 1.0;
        setState (info.id, ready);
    }

    /** The verified original vanished while we waited for another instance's
        conversion. Return to Missing instead of launching a converter against
        a missing input (or leaving the UI stuck on Preparing). */
    void markOriginalGoneIfPreparing (const ModelInfo& info)
    {
        std::lock_guard<std::mutex> guard (lock);
        auto found = states.find (keyFor (info.id));
        if (found == states.end() || found->second.phase != Phase::Preparing)
            return;
        State missing;
        if (weightsFileFor (info).existsAsFile())
            missing.message = "Weight file size does not match the catalog.";
        found->second = missing;
    }

    void publishPrepareProgress (const juce::String& id, double fraction)
    {
        std::lock_guard<std::mutex> guard (lock);
        auto found = states.find (keyFor (id));
        if (found == states.end() || found->second.phase != Phase::Preparing)
            return;
        found->second.prepareProgress = juce::jlimit (0.0, 1.0, fraction);
        const auto percent = juce::roundToInt (found->second.prepareProgress * 100.0);
        found->second.message = "Preparing native weights  " + juce::String (percent) + "%";
    }

    void failPreparation (const ModelInfo& info, const juce::String& reason, const juce::String& detail)
    {
        logConversion ("FAILED " + info.id + ": " + reason + (detail.isNotEmpty() ? " | " + detail : juce::String()));
        State failed;
        failed.phase = Phase::Failed;
        failed.message = reason;
        if (detail.isNotEmpty())
            failed.message += " (" + detail.substring (0, 180) + ")";
        setState (info.id, failed);
    }

    /** Requests cancellation of one worker and kills its converter if one is
        running. Caller must hold `lock`. Killing the child closes its output
        pipe, which unblocks a worker waiting inside readProcessOutput(), so
        remove(), destruction and superseding launches do not have to wait for
        a quiet converter to print or exit on its own. */
    void cancelWorkerLocked (const juce::String& key, const std::shared_ptr<std::atomic<bool>>& cancellation)
    {
        if (cancellation != nullptr)
            cancellation->store (true);
        auto found = activeProcesses.find (key);
        if (found != activeProcesses.end() && found->second != nullptr)
            found->second->kill();
    }

    void clearActiveProcess (const juce::String& key, juce::ChildProcess* process)
    {
        std::lock_guard<std::mutex> guard (lock);
        auto found = activeProcesses.find (key);
        if (found != activeProcesses.end() && found->second == process)
            activeProcesses.erase (found);
    }

    void launchPreparation (const ModelInfo& info)
    {
        const auto key = keyFor (info.id);
        auto cancellation = std::make_shared<std::atomic<bool>> (false);
        std::thread previous;
        {
            std::lock_guard<std::mutex> guard (lock);
            auto old = conversionWorkers.find (key);
            if (old != conversionWorkers.end())
            {
                previous = std::move (old->second);
                conversionWorkers.erase (old);
            }
            std::shared_ptr<std::atomic<bool>> previousCancellation;
            auto oldCancellation = conversionCancel.find (key);
            if (oldCancellation != conversionCancel.end())
                previousCancellation = oldCancellation->second;
            // A superseded worker may be waiting for another process's
            // conversion lock or running its converter. Ask it to stop (and
            // kill its converter) before joining so the caller, including
            // refresh on the UI thread, never waits on a stale preparation,
            // and so two workers of this instance never convert at once.
            cancelWorkerLocked (key, previousCancellation);
            conversionCancel[key] = cancellation;
        }
        if (previous.joinable())
            previous.join();
        std::thread worker ([this, info, key, cancellation]
        {
            runPreparation (info, cancellation);
        });
        std::lock_guard<std::mutex> guard (lock);
        conversionWorkers[key] = std::move (worker);
    }

    void runPreparation (const ModelInfo& info, const std::shared_ptr<std::atomic<bool>>& cancellation)
    {
        if (shuttingDown.load() || cancellation->load())
            return;
        const auto key = keyFor (info.id);

        // Serialize native conversion across every plug-in instance watching
        // the same model directory. Without this, each instance launches its
        // own converter, they delete and publish over one another, and the
        // losers log a misleading FAILED even though the model is usable.
        const auto conversionLock = acquireConversionLock (info, cancellation);
        if (conversionLock.fd < 0)
        {
            if (conversionLock.cancelled || shuttingDown.load() || cancellation->load())
                return;
            failPreparation (info, "Could not prepare native weights for " + info.name + ".", conversionLock.error);
            return;
        }
        const ScopedConversionLock conversionGuard (conversionLock.fd);
        if (shuttingDown.load() || cancellation->load())
            return;

        // Under the lock, re-check the inputs rather than trusting the state
        // seen when preparation was requested. The verified original may have
        // been removed while we waited (remove() on this or another instance).
        const auto original = weightsFileFor (info);
        if (! original.existsAsFile() || original.getSize() != info.weightSizeBytes)
        {
            markOriginalGoneIfPreparing (info);
            return;
        }

        const auto native = nativeFileFor (info);
        if (nativeReady (info))
        {
            // Another instance finished conversion while we were waiting (or
            // between the request and taking the lock). Its output is healthy:
            // reuse it without deleting it, launching a converter or failing.
            logConversion ("REUSED " + info.id + " nativeReady=true (prepared by another instance)");
            markInstalled (info);
            return;
        }

        const auto converter = converterFile();
        if (! converter.existsAsFile())
        {
            failPreparation (info, "Native model converter is missing. Reinstall Stemline.", {});
            return;
        }

        // Only the lock owner reaches this point. Any output still present is
        // stale or partial (nativeReady() was false), so remove it before the
        // converter publishes a fresh native.safetensors.
        logConversion ("START " + info.id + " using " + converter.getFullPathName());
        native.deleteFile();
        juce::ChildProcess process;
        const juce::StringArray arguments {
            converter.getFullPathName(), "--arch", info.architecture,
            "--input", weightsFileFor (info).getFullPathName(),
            "--output", native.getFullPathName()
        };
        if (! process.start (arguments, juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr))
        {
            logConversion ("FAILED " + info.id + ": ChildProcess could not start " + converter.getFullPathName());
            failPreparation (info, "Could not start native weight preparation.", {});
            return;
        }
        {
            std::lock_guard<std::mutex> guard (lock);
            activeProcesses[key] = &process;
        }
        struct ActiveProcessGuard
        {
            Impl& owner;
            juce::String key;
            juce::ChildProcess* process;
            ~ActiveProcessGuard() { owner.clearActiveProcess (key, process); }
        } activeProcessGuard { *this, key, &process };
        juce::String pending, diagnostics;
        auto drain = [&]
        {
            char buffer[4096];
            for (;;)
            {
                const int count = process.readProcessOutput (buffer, static_cast<int> (sizeof (buffer)));
                if (count <= 0)
                    break;
                pending += juce::String::fromUTF8 (buffer, count);
                for (;;)
                {
                    const int newline = pending.indexOfChar ('\n');
                    if (newline < 0)
                        break;
                    const auto line = pending.substring (0, newline).trim();
                    pending = pending.substring (newline + 1);
                    if (line.startsWith ("PROGRESS "))
                    {
                        const auto token = line.substring (9).upToFirstOccurrenceOf (" ", false, false);
                        publishPrepareProgress (info.id, token.getDoubleValue());
                    }
                    else if (line.startsWith ("stemline-model-convert error:"))
                    {
                        diagnostics = line.fromFirstOccurrenceOf ("error:", false, false).trim();
                    }
                }
            }
        };
        bool cancelled = false;
        while (process.isRunning())
        {
            if (cancellation->load() || shuttingDown.load())
            {
                cancelled = true;
                process.kill();
                break;
            }
            drain();
            std::this_thread::sleep_for (std::chrono::milliseconds (60));
        }
        drain();
        const juce::uint32 exitCode = process.getExitCode();
        const bool produced = nativeReady (info);
        // A cancellation requested while drain() was blocked has already
        // killed this converter, so the loop may have exited naturally.
        cancelled = cancelled || cancellation->load() || shuttingDown.load();
        logConversion ("EXIT " + info.id + " code=" + juce::String (exitCode) + " nativeReady=" + (produced ? "true" : "false")
                       + " cancelled=" + (cancelled ? "true" : "false") + (diagnostics.isNotEmpty() ? " detail=" + diagnostics : juce::String()));
        if (cancelled)
        {
            // A killed converter must not leave a partial file behind that a
            // waiting instance would mistake for a completed conversion.
            native.deleteFile();
            return;
        }
        const bool success = exitCode == 0 && produced;
        if (! success)
        {
            // Failed output is stale/partial by definition. Delete it while
            // still holding the lock so waiters retry cleanly instead of
            // promoting a corrupt >16-byte file to Installed.
            native.deleteFile();
            failPreparation (info, "Could not prepare native weights for " + info.name + ".", diagnostics);
            return;
        }
        markInstalled (info);
    }

    void joinWorker (const juce::String& key)
    {
        std::thread worker;
        std::shared_ptr<std::atomic<bool>> cancellation;
        {
            std::lock_guard<std::mutex> guard (lock);
            auto found = conversionWorkers.find (key);
            if (found != conversionWorkers.end())
            {
                worker = std::move (found->second);
                conversionWorkers.erase (found);
            }
            auto flag = conversionCancel.find (key);
            if (flag != conversionCancel.end())
            {
                cancellation = flag->second;
                conversionCancel.erase (flag);
            }
            cancelWorkerLocked (key, cancellation);
        }
        if (worker.joinable())
            worker.join();
    }

    void refreshState (const ModelInfo& info)
    {
        bool launch = false;
        {
            std::lock_guard<std::mutex> guard (lock);
            auto& state = states[keyFor (info.id)];
            const bool exists = weightsFileFor (info).existsAsFile();
            if (state.phase == Phase::Downloading || state.phase == Phase::Verifying || state.phase == Phase::Preparing)
                return;
            const bool originalReady = exists && weightsFileFor (info).getSize() == info.weightSizeBytes;
            if (originalReady && nativeReady (info))
            {
                state.phase = Phase::Installed;
                state.downloaded = info.weightSizeBytes;
                state.total = info.weightSizeBytes;
                state.prepareProgress = 1.0;
                state.message = {};
            }
            else if (originalReady)
            {
                // The verified original checkpoint is present but the native
                // helper's safetensors file is not. Prepare it locally in a
                // pure C++ child process, without downloading anything else.
                if (state.phase == Phase::Missing || state.phase == Phase::Installed)
                {
                    state.phase = Phase::Preparing;
                    state.downloaded = info.weightSizeBytes;
                    state.total = info.weightSizeBytes;
                    state.prepareProgress = 0.0;
                    state.message = "Preparing native weights";
                    launch = true;
                }
            }
            else if (state.phase == Phase::Installed || state.phase == Phase::Preparing)
            {
                state.phase = Phase::Missing;
                state.downloaded = 0;
                state.prepareProgress = 0.0;
                state.message = exists ? juce::String ("Weight file size does not match the catalog.") : juce::String();
            }
        }
        if (launch)
            launchPreparation (info);
    }

    void start (const ModelInfo& info)
    {
        if (! paths::ensureDirectories())
        {
            State failed;
            failed.phase = Phase::Failed;
            failed.message = "Could not create " + paths::dataDir().getFullPathName();
            setState (info.id, failed);
            return;
        }

        const auto key = keyFor (info.id);
        const auto modelDirectory = paths::modelDir (info.id);
        if (! modelDirectory.createDirectory())
        {
            State failed;
            failed.phase = Phase::Failed;
            failed.message = "Could not create " + modelDirectory.getFullPathName();
            setState (info.id, failed);
            return;
        }

        const auto part = partFileFor (info);
        part.deleteFile();
        juce::String startedSourceUrl;
        {
            // Keep the task map and downloading state under the same lock as
            // the listener callbacks. A tiny or immediately failing transfer
            // can finish on its download thread before downloadToFile returns.
            std::lock_guard<std::mutex> guard (lock);
            if (tasks.find (key) != tasks.end())
                return;
            const auto sourceUrl = effectiveSourceUrlFor (info);
            juce::URL url (sourceUrl);
            auto task = url.downloadToFile (part, juce::URL::DownloadTaskOptions {}.withListener (this));
            if (task == nullptr)
            {
                State failedState;
                failedState.phase = Phase::Failed;
                failedState.message = "Could not start the download from " + sourceForLog (sourceUrl)
                               + ". Check your connection or change the model source.";
                states[key] = failedState;
                return;
            }
            State state;
            state.phase = Phase::Downloading;
            state.total = info.weightSizeBytes;
            state.message = "Connecting to " + url.getDomain();
            state.sourceUrl = sourceUrl;
            tasks[key] = std::move (task);
            states[key] = state;
            startedSourceUrl = sourceUrl;
        }
        logDownload ("START " + info.id + " source=" + sourceForLog (startedSourceUrl));
    }

    void progress (juce::URL::DownloadTask* task, juce::int64 bytesDownloaded, juce::int64 totalLength) override
    {
        std::lock_guard<std::mutex> guard (lock);
        for (auto& entry : tasks)
        {
            if (entry.second.get() != task)
                continue;
            auto& state = states[entry.first];
            if (state.phase != Phase::Downloading)
                return;
            state.downloaded = bytesDownloaded;
            if (totalLength > 0)
                state.total = totalLength;
            if (state.message.startsWith ("Connecting to "))
            {
                const auto host = juce::URL (state.sourceUrl).getDomain();
                state.message = host.isNotEmpty() ? "Downloading from " + host : juce::String ("Downloading");
            }
            return;
        }
    }

    void finished (juce::URL::DownloadTask* task, bool success) override
    {
        juce::String id;
        juce::String sourceUrl;
        int httpStatus = -1;
        {
            std::lock_guard<std::mutex> guard (lock);
            for (const auto& entry : tasks)
            {
                if (entry.second.get() == task)
                {
                    id = entry.first;
                    break;
                }
            }
            if (id.isEmpty())
                return;
            auto& state = states[id];
            if (state.phase != Phase::Downloading)
                return;
            sourceUrl = state.sourceUrl;
            state.phase = Phase::Verifying;
            state.message = "Verifying SHA-256...";
        }
        if (task != nullptr)
            httpStatus = task->statusCode();

        const auto* info = ModelCatalog::find (id);
        if (info == nullptr)
            return;

        const auto part = partFileFor (*info);
        const auto finalFile = weightsFileFor (*info);
        State result;
        result.total = info->weightSizeBytes;
        result.sourceUrl = sourceUrl;

        if (! success)
        {
            part.deleteFile();
            result.phase = Phase::Failed;
            const auto where = sourceForLog (sourceUrl);
            if (httpStatus >= 400)
                result.message = "Download failed (HTTP " + juce::String (httpStatus) + ") from " + where
                               + ". Check the source URL or choose another source.";
            else
                result.message = "Download failed from " + where
                               + ". Check your connection or change the model source.";
            logDownload ("FAILED " + info->id + " source=" + where
                         + (httpStatus > 0 ? " http=" + juce::String (httpStatus) : juce::String()));
            setState (info->id, result);
            return;
        }

        // Compatibility gate: the candidate must be the exact pinned checkpoint
        // this build's native converter and MLX helper support, not just a file
        // that happens to have the right extension or size.
        const auto validation = validateWeightFile (part, *info);
        if (! validation.valid)
        {
            part.deleteFile();
            result.phase = Phase::Failed;
            result.message = validation.error;
            logDownload ("REJECTED " + info->id + " source=" + sourceForLog (sourceUrl)
                         + " size=" + juce::String (validation.actualSizeBytes) + "/" + juce::String (info->weightSizeBytes)
                         + " sha256=" + (validation.actualSha256.isNotEmpty() ? validation.actualSha256 : juce::String ("unreadable"))
                         + " expected=" + info->weightSha256 + " reason=" + validation.error);
            setState (info->id, result);
            return;
        }
        if (! finalFile.deleteFile() || ! part.moveFileTo (finalFile))
        {
            result.phase = Phase::Failed;
            result.message = "Verified the download, but could not install it in " + paths::modelDir (info->id).getFullPathName();
            logDownload ("FAILED " + info->id + " install target=" + finalFile.getFullPathName());
            setState (info->id, result);
            return;
        }
        logDownload ("VERIFIED " + info->id + " source=" + sourceForLog (sourceUrl)
                     + " size=" + juce::String (info->weightSizeBytes) + " sha256=" + info->weightSha256);
        // A newly verified original gets a preparation pass, but no native
        // output is deleted here: another instance may already be converting
        // or may have just published a healthy native.safetensors. The worker
        // makes that decision under the cross-process conversion lock.
        result.phase = Phase::Preparing;
        result.downloaded = info->weightSizeBytes;
        result.total = info->weightSizeBytes;
        result.prepareProgress = 0.0;
        result.message = "Preparing native weights";
        setState (info->id, result);
        launchPreparation (*info);
    }
};

ModelManager::ModelManager() : impl (std::make_unique<Impl>()) {}
ModelManager::~ModelManager() = default;

std::vector<ModelView> ModelManager::getSnapshot() const
{
    std::vector<ModelView> result;
    for (const auto& info : ModelCatalog::all())
    {
        ModelView view;
        view.info = info;
        State state;
        {
            std::lock_guard<std::mutex> guard (impl->lock);
            const auto found = impl->states.find (Impl::keyFor (info.id));
            if (found != impl->states.end())
                state = found->second;
        }
        view.installed = state.phase == Phase::Installed
            && impl->weightsFileFor (info).existsAsFile()
            && impl->nativeReady (info);
        view.downloading = state.phase == Phase::Downloading;
        view.verifying = state.phase == Phase::Verifying;
        view.preparing = state.phase == Phase::Preparing;
        view.bytesDownloaded = state.downloaded;
        view.totalBytes = state.total > 0 ? state.total : info.weightSizeBytes;
        if (view.preparing)
            view.progress = juce::jlimit (0.0, 1.0, state.prepareProgress);
        else
            view.progress = view.totalBytes > 0 ? juce::jlimit (0.0, 1.0, static_cast<double> (state.downloaded) / static_cast<double> (view.totalBytes)) : 0.0;
        view.message = state.message;
        view.sourceUrl = impl->effectiveSourceUrlFor (info);
        view.customSource = impl->hasCustomSourceFor (info);
        result.push_back (std::move (view));
    }
    return result;
}

void ModelManager::refresh()
{
    for (const auto& info : ModelCatalog::all())
        impl->refreshState (info);
}

void ModelManager::download (const juce::String& modelId)
{
    if (const auto* info = ModelCatalog::find (modelId))
    {
        impl->refreshState (*info);
        bool shouldStart = false;
        bool retryPreparation = false;
        {
            std::lock_guard<std::mutex> guard (impl->lock);
            const auto key = Impl::keyFor (info->id);
            const auto current = impl->states[key];
            if (current.phase == Phase::Failed)
            {
                const auto original = impl->weightsFileFor (*info);
                if (original.existsAsFile() && original.getSize() == info->weightSizeBytes && ! impl->nativeReady (*info))
                {
                    auto& state = impl->states[key];
                    state.phase = Phase::Preparing;
                    state.downloaded = info->weightSizeBytes;
                    state.total = info->weightSizeBytes;
                    state.prepareProgress = 0.0;
                    state.message = "Preparing native weights";
                    retryPreparation = true;
                }
            }
            if (! retryPreparation && current.phase != Phase::Installed && current.phase != Phase::Downloading
                && current.phase != Phase::Verifying && current.phase != Phase::Preparing)
            {
                // A finished task object may still be in the map from the
                // previous attempt. Erasing it here is safe: the callback has
                // returned and this runs on the message thread.
                auto stale = impl->tasks.find (key);
                if (stale != impl->tasks.end())
                {
                    stale->second.reset();
                    impl->tasks.erase (stale);
                }
                shouldStart = true;
            }
        }
        if (retryPreparation)
            impl->launchPreparation (*info);
        if (shouldStart)
            impl->start (*info);
    }
}

void ModelManager::cancelDownload (const juce::String& modelId)
{
    const auto* info = ModelCatalog::find (modelId);
    if (info == nullptr)
        return;
    const auto key = Impl::keyFor (info->id);
    std::lock_guard<std::mutex> guard (impl->lock);
    auto found = impl->tasks.find (key);
    if (found != impl->tasks.end())
    {
        found->second.reset();
        impl->tasks.erase (found);
    }
    impl->partFileFor (*info).deleteFile();
    State state;
    state.message = "Download cancelled.";
    impl->states[key] = state;
}

void ModelManager::remove (const juce::String& modelId)
{
    const auto* info = ModelCatalog::find (modelId);
    if (info == nullptr)
        return;
    cancelDownload (modelId);
    impl->joinWorker (Impl::keyFor (info->id));
    paths::modelDir (info->id).deleteRecursively();
    State missing;
    {
        std::lock_guard<std::mutex> guard (impl->lock);
        impl->states[Impl::keyFor (info->id)] = missing;
    }
}

juce::File ModelManager::weightsFile (const ModelInfo& info) const { return impl->weightsFileFor (info); }
juce::File ModelManager::configFile (const ModelInfo& info) const { return impl->configFileFor (info); }

bool ModelManager::isInstalled (const juce::String& modelId, juce::String* reason) const
{
    const auto* info = ModelCatalog::find (modelId);
    if (info == nullptr)
    {
        if (reason != nullptr) *reason = "Unknown model: " + modelId;
        return false;
    }
    const auto weights = impl->weightsFileFor (*info);
    if (! weights.existsAsFile())
    {
        if (reason != nullptr) *reason = info->name + " is not downloaded yet.";
        return false;
    }
    if (weights.getSize() != info->weightSizeBytes)
    {
        if (reason != nullptr) *reason = info->name + " weights are incomplete. Remove and download the model again.";
        return false;
    }
    if (! impl->nativeReady (*info))
    {
        if (reason != nullptr) *reason = info->name + " is still being prepared for native inference.";
        return false;
    }
    if (! impl->configFileFor (*info).existsAsFile())
    {
        if (reason != nullptr) *reason = info->name + " config is missing. Reopen Stemline to restore bundled configs.";
        return false;
    }
    return true;
}

void ModelManager::ensureConfigs()
{
    for (const auto& info : ModelCatalog::all())
    {
        if (! impl->weightsFileFor (info).existsAsFile())
            continue;
        const auto configFile = impl->configFileFor (info);
        if (configFile.existsAsFile())
            continue;
        const char* data = nullptr;
        int size = 0;
        if (ModelCatalog::configData (info.configAsset, data, size))
            configFile.replaceWithData (data, static_cast<size_t> (size));
    }
}

juce::String ModelManager::normaliseModelSourceUrl (const juce::String& url)
{
    const auto trimmed = url.trim();
    const auto colon = trimmed.indexOfChar (':');
    if (colon <= 0)
        return trimmed;
    const auto scheme = trimmed.substring (0, colon).toLowerCase();
    const auto rest = trimmed.substring (colon);
    return scheme + rest;
}

bool ModelManager::isValidModelSourceUrl (const juce::String& rawUrl, juce::String* reason)
{
    const auto fail = [reason] (const juce::String& message)
    {
        if (reason != nullptr)
            *reason = message;
        return false;
    };

    const auto url = rawUrl.trim();
    if (url.isEmpty())
        return fail ("Enter a download URL.");
    if (url.length() > 4096)
        return fail ("The URL is too long (maximum 4096 characters).");
    for (const auto character : url)
        if (character <= 0x20 || character == 0x7f)
            return fail ("The URL cannot contain spaces or control characters.");

    const auto colon = url.indexOfChar (':');
    if (colon <= 0)
        return fail ("Enter a full http:// or https:// URL.");
    const auto scheme = url.substring (0, colon).toLowerCase();
    if (scheme != "http" && scheme != "https")
        return fail ("Only http:// and https:// download sources are supported.");
    const auto afterScheme = url.substring (colon + 1);
    if (! afterScheme.startsWith ("//"))
        return fail ("Enter a full http:// or https:// URL.");

    const auto rest = afterScheme.substring (2);
    if (rest.isEmpty())
        return fail ("The URL is missing a host name.");
    auto authority = rest.upToFirstOccurrenceOf ("/", false, false)
                         .upToFirstOccurrenceOf ("?", false, false)
                         .upToFirstOccurrenceOf ("#", false, false);
    if (authority.isEmpty())
        return fail ("The URL is missing a host name.");
    if (authority.containsChar ('@'))
        authority = authority.fromLastOccurrenceOf ("@", false, false);
    if (authority.isEmpty())
        return fail ("The URL is missing a host name.");

    juce::String host, port;
    if (authority.startsWithChar ('['))
    {
        const auto close = authority.indexOfChar (']');
        if (close <= 1)
            return fail ("The URL has an invalid host name.");
        host = authority.substring (1, close);
        if (close + 1 < authority.length())
        {
            if (authority[close + 1] != ':')
                return fail ("The URL has an invalid host name.");
            port = authority.substring (close + 2);
        }
    }
    else
    {
        const auto portSep = authority.indexOfChar (':');
        if (portSep >= 0)
        {
            host = authority.substring (0, portSep);
            port = authority.substring (portSep + 1);
        }
        else
        {
            host = authority;
        }
    }
    if (host.isEmpty())
        return fail ("The URL is missing a host name.");
    if (host.containsAnyOf ("<>\"'\\^`{|}/") || host.startsWithChar ('.') || host.endsWithChar ('.') || host.contains (".."))
        return fail ("The URL has an invalid host name.");
    if (authority.endsWithChar (':') || port.isNotEmpty())
    {
        if (port.isEmpty() || ! port.containsOnly ("0123456789"))
            return fail ("The URL has an invalid port.");
        const auto portNumber = port.getLargeIntValue();
        if (portNumber <= 0 || portNumber > 65535)
            return fail ("The URL port must be between 1 and 65535.");
    }
    return true;
}

ModelFileValidation ModelManager::validateWeightFile (const juce::File& file, const ModelInfo& info)
{
    ModelFileValidation result;
    if (! file.existsAsFile())
    {
        result.error = "Downloaded file is missing. The source may be unavailable or moved.";
        return result;
    }
    result.actualSizeBytes = file.getSize();
    if (result.actualSizeBytes != info.weightSizeBytes)
    {
        result.error = "Downloaded file is not the pinned " + info.name + " checkpoint: expected "
                     + juce::String (info.weightSizeBytes) + " bytes, got "
                     + juce::String (result.actualSizeBytes)
                     + ". It may be incomplete, corrupted or a different model.";
        return result;
    }
    result.actualSha256 = sha256OfFile (file);
    if (result.actualSha256.isEmpty())
    {
        result.error = "Could not read the downloaded file for SHA-256 verification.";
        return result;
    }
    if (! result.actualSha256.equalsIgnoreCase (info.weightSha256))
    {
        result.error = "Downloaded file failed the compatibility check: SHA-256 does not match the pinned "
                     + info.name + " checkpoint. It is corrupted or a different model, so it was discarded.";
        return result;
    }
    result.valid = true;
    return result;
}

std::vector<ModelSourceSetting> ModelManager::getModelSources() const
{
    std::vector<ModelSourceSetting> result;
    std::lock_guard<std::mutex> guard (impl->sourceLock);
    for (const auto& info : ModelCatalog::all())
    {
        ModelSourceSetting setting;
        setting.modelId = info.id;
        setting.modelName = info.name;
        setting.defaultUrl = info.weightUrl;
        const auto found = impl->sourceOverrides.find (Impl::keyFor (info.id));
        setting.custom = found != impl->sourceOverrides.end() && found->second.isNotEmpty();
        setting.effectiveUrl = setting.custom ? found->second : info.weightUrl;
        result.push_back (std::move (setting));
    }
    return result;
}

bool ModelManager::setModelSources (const std::map<juce::String, juce::String>& requestedUrls, juce::String* error)
{
    if (error != nullptr)
        error->clear();
    std::lock_guard<std::mutex> guard (impl->sourceLock);
    auto updated = impl->sourceOverrides;
    for (const auto& [modelId, rawUrl] : requestedUrls)
    {
        const auto* info = ModelCatalog::find (modelId);
        if (info == nullptr)
        {
            if (error != nullptr)
                *error = "Unknown model: " + modelId;
            return false;
        }
        const auto url = normaliseModelSourceUrl (rawUrl);
        const auto key = Impl::keyFor (info->id);
        if (url.isEmpty())
        {
            updated.erase (key);
            continue;
        }
        juce::String reason;
        if (! isValidModelSourceUrl (url, &reason))
        {
            if (error != nullptr)
                *error = info->name + ": " + reason;
            return false;
        }
        if (url == normaliseModelSourceUrl (info->weightUrl))
            updated.erase (key);
        else
            updated[key] = url;
    }
    if (updated == impl->sourceOverrides)
        return true;
    juce::String writeError;
    if (! impl->persistSourcesLocked (updated, &writeError))
    {
        if (error != nullptr)
            *error = writeError.isNotEmpty() ? writeError : juce::String ("Could not save model sources.");
        return false;
    }
    impl->sourceOverrides = std::move (updated);
    return true;
}

bool ModelManager::setModelSourceUrl (const juce::String& modelId, const juce::String& url, juce::String* error)
{
    return setModelSources ({ { modelId, url } }, error);
}

bool ModelManager::resetModelSourceUrl (const juce::String& modelId, juce::String* error)
{
    return setModelSources ({ { modelId, juce::String() } }, error);
}

bool ModelManager::resetAllModelSources (juce::String* error)
{
    if (error != nullptr)
        error->clear();
    std::lock_guard<std::mutex> guard (impl->sourceLock);
    if (impl->sourceOverrides.empty())
        return true;
    juce::String writeError;
    if (! impl->persistSourcesLocked ({}, &writeError))
    {
        if (error != nullptr)
            *error = writeError.isNotEmpty() ? writeError : juce::String ("Could not save model sources.");
        return false;
    }
    impl->sourceOverrides.clear();
    return true;
}

juce::String ModelManager::sourceUrlFor (const ModelInfo& info) const
{
    return impl->effectiveSourceUrlFor (info);
}

bool ModelManager::hasCustomSource (const ModelInfo& info) const
{
    return impl->hasCustomSourceFor (info);
}

} // namespace stemline
