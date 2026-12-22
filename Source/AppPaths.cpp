#include "AppPaths.h"

#include <array>

namespace stemline
{
namespace
{
    juce::String envOrEmpty (const char* name)
    {
        return juce::SystemStats::getEnvironmentVariable (name, {}).trim();
    }

    juce::File fromEnvironmentOrDefault (const char* envName, const juce::File& fallback)
    {
        const auto value = envOrEmpty (envName);
        if (value.isEmpty())
            return fallback;
        const auto configured = juce::File (value);
        return juce::File::isAbsolutePath (value) ? configured : juce::File::getCurrentWorkingDirectory().getChildFile (value);
    }
}

namespace paths
{
    juce::File dataDir()
    {
        // On macOS JUCE's userApplicationDataDirectory is ~/Library, so spell
        // out Application Support to keep the conventional location.
        const auto fallback = juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
                                  .getChildFile ("Application Support")
                                  .getChildFile ("Stemline");
        return fromEnvironmentOrDefault ("STEMLINE_DATA_DIR", fallback);
    }

    juce::File modelsDir()          { return dataDir().getChildFile ("models"); }
    juce::File modelDir (const juce::String& modelId)
    {
        return modelsDir().getChildFile (modelId.retainCharacters ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"));
    }
    juce::File jobsDir()            { return dataDir().getChildFile ("jobs"); }
    juce::File logsDir()            { return dataDir().getChildFile ("logs"); }

    juce::File runtimeDir()
    {
        // A per-user runtime (scripts/install_local.sh or the development
        // build) takes precedence. Release installers place the shared native
        // runtime under /Library/Application Support so one installation can
        // serve every user; fall back to it when no user runtime exists.
        if (envOrEmpty ("STEMLINE_RUNTIME_DIR").isNotEmpty())
            return fromEnvironmentOrDefault ("STEMLINE_RUNTIME_DIR", {});

        const auto userRuntime = dataDir().getChildFile ("runtime");
        if (userRuntime.isDirectory())
            return userRuntime;

        const auto systemRuntime = juce::File ("/Library/Application Support/Stemline/runtime");
        if (systemRuntime.isDirectory())
            return systemRuntime;

        return userRuntime;
    }

    juce::File nativeHelper()
    {
        return fromEnvironmentOrDefault ("STEMLINE_NATIVE_HELPER", runtimeDir().getChildFile ("app/native/bin/stemline-mlx-native"));
    }

    bool ensureDirectories()
    {
        return dataDir().createDirectory()
            && modelsDir().createDirectory()
            && jobsDir().createDirectory()
            && logsDir().createDirectory();
    }
}

juce::String BackendSettings::resolvedPythonPath() const
{
    const auto fromEnv = juce::SystemStats::getEnvironmentVariable ("STEMLINE_PYTHON", {}).trim();
    if (fromEnv.isNotEmpty())
        return fromEnv;
    return paths::runtimeDir().getChildFile ("python/bin/python3.12").getFullPathName();
}

juce::String BackendSettings::resolvedForkPath() const
{
    const auto fromEnv = juce::SystemStats::getEnvironmentVariable ("STEMLINE_MSST_PATH", {}).trim();
    if (fromEnv.isNotEmpty())
        return fromEnv;
    return paths::runtimeDir().getChildFile ("app/msst").getFullPathName();
}

juce::String BackendSettings::resolvedWorkerPath() const
{
    const auto fromEnv = juce::SystemStats::getEnvironmentVariable ("STEMLINE_WORKER", {}).trim();
    if (fromEnv.isNotEmpty())
        return fromEnv;
    return paths::runtimeDir().getChildFile ("app/stemline_worker.py").getFullPathName();
}

bool BackendSettings::isRuntimeInstalled() const
{
    // A native MLX helper is a standalone backend for its supported models.
    // Python is only required when the selected architecture still needs the
    // packaged interpreter/worker path.
    const bool pythonBackend = juce::File (resolvedPythonPath()).existsAsFile()
        && juce::File (resolvedWorkerPath()).existsAsFile()
        && juce::File (resolvedForkPath()).getChildFile ("utils/mlx_engine.py").existsAsFile();
    const bool nativeBackend = paths::nativeHelper().existsAsFile();
    return pythonBackend || nativeBackend;
}

int canonicalStemIndex (const juce::String& id)
{
    const auto clean = id.toLowerCase();
    for (int i = 0; i < numCanonicalStems; ++i)
        if (clean == canonicalStemIds[i])
            return i;
    return -1;
}

juce::String canonicalStemId (int index)
{
    if (juce::isPositiveAndBelow (index, numCanonicalStems))
        return canonicalStemIds[index];
    return {};
}

juce::String canonicalStemName (int index)
{
    if (juce::isPositiveAndBelow (index, numCanonicalStems))
        return canonicalStemNames[index];
    return "Stem";
}

juce::String displayStemName (const juce::String& id)
{
    const auto index = canonicalStemIndex (id);
    if (index >= 0)
        return canonicalStemName (index);
    return id.substring (0, 1).toUpperCase() + id.substring (1).replace ("_", " ");
}

} // namespace stemline
