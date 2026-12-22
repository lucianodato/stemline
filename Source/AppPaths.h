#pragma once

#include <juce_core/juce_core.h>

namespace stemline
{
namespace paths
{
    /** Root for weights, cached stems, jobs and the packaged Metal runtime.

        STEMLINE_DATA_DIR is useful for development and automated tests. A normal
        installed plug-in uses ~/Library/Application Support/Stemline.
    */
    juce::File dataDir();
    juce::File modelsDir();
    juce::File modelDir (const juce::String& modelId);
    juce::File jobsDir();
    juce::File logsDir();

    /** Packaged native runtime (or optional interpreter, packages, worker and
        patched fork). install_local.sh places it at <dataDir>/runtime; a
        release .pkg installs it at /Library/Application Support/Stemline/runtime
        and is used when no per-user runtime exists. Nothing here points at the
        developer checkout or its .venv.
    */
    juce::File runtimeDir();
    /** Optional native C++/MLX helper. It has no Python dependency. */
    juce::File nativeHelper();

    /** Creates the persistent directories. Returns false if the data directory
        cannot be created, in which case callers surface a useful UI error.
    */
    bool ensureDirectories();
}

struct BackendSettings
{
    /** Packaged runtime locations. Environment variables STEMLINE_PYTHON,
        STEMLINE_WORKER, STEMLINE_MSST_PATH and STEMLINE_RUNTIME_DIR remain
        available for automated development and diagnostics only; the plug-in
        has no user-facing path configuration.
    */
    juce::String resolvedPythonPath() const;
    juce::String resolvedForkPath() const;
    juce::String resolvedWorkerPath() const;
    bool isRuntimeInstalled() const;
};

constexpr int numCanonicalStems = 17;

/** Stable order shared by the mixer UI, persisted state and renderer. */
constexpr const char* canonicalStemIds[numCanonicalStems] =
{
    "vocals", "drums", "bass", "other", "guitar", "piano", "instrumental",
    "kick", "snare", "toms", "hh", "ride", "crash",
    "noreverb", "reverb", "dry", "noise"
};

constexpr const char* canonicalStemNames[numCanonicalStems] =
{
    "Vocals", "Drums", "Bass", "Other", "Guitar", "Piano", "Instrumental",
    "Kick", "Snare", "Toms", "Hi-Hat", "Ride", "Crash",
    "Dry", "Reverb", "Dry", "Noise"
};

int canonicalStemIndex (const juce::String& id);
juce::String canonicalStemId (int index);
juce::String canonicalStemName (int index);
juce::String displayStemName (const juce::String& id);

} // namespace stemline
