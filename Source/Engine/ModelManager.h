#pragma once

#include "ModelCatalog.h"

#include <map>
#include <memory>
#include <vector>

namespace stemline
{
struct ModelView
{
    ModelInfo info;
    bool installed = false;
    bool downloading = false;
    bool verifying = false;
    bool preparing = false;
    double progress = 0.0;
    juce::int64 bytesDownloaded = 0;
    juce::int64 totalBytes = 0;
    juce::String message;
    /** Effective download URL for this model (custom override or catalog default). */
    juce::String sourceUrl;
    bool customSource = false;
};

/** User-visible source configuration for one catalog model. */
struct ModelSourceSetting
{
    juce::String modelId;
    juce::String modelName;
    juce::String defaultUrl;
    juce::String effectiveUrl;
    bool custom = false;
};

/** Result of checking a downloaded file against the catalog's pinned size and SHA-256. */
struct ModelFileValidation
{
    bool valid = false;
    juce::String error;
    juce::String actualSha256;
    juce::int64 actualSizeBytes = 0;
};

/** Owns model downloads, SHA-256 verification and local installation state.

    Downloads run through JUCE's native URL downloader. The weight is written
    to a .part file, checked against the pinned size and SHA-256 from the
    catalog, and only then moved into the model directory.

    Each model can download from its catalog publisher URL or from a user
    supplied mirror. Overrides are validated as http(s) URLs, persisted to
    <dataDir>/model-sources.json, and still pass through the exact same pinned
    size + SHA-256 compatibility check before installation.
*/
class ModelManager
{
public:
    ModelManager();
    ~ModelManager();

    std::vector<ModelView> getSnapshot() const;
    void refresh();
    void download (const juce::String& modelId);
    void cancelDownload (const juce::String& modelId);
    void remove (const juce::String& modelId);

    juce::File weightsFile (const ModelInfo& info) const;
    juce::File configFile (const ModelInfo& info) const;
    bool isInstalled (const juce::String& modelId, juce::String* reason = nullptr) const;
    void ensureConfigs();

    /** Returns default and effective download sources for every catalog model. */
    std::vector<ModelSourceSetting> getModelSources() const;
    /** Applies a batch of per-model URL overrides atomically. An empty URL
        restores that model's default publisher URL. Omitted models keep their
        current setting. Returns false without changing anything if any URL is
        invalid or the settings file cannot be written. */
    bool setModelSources (const std::map<juce::String, juce::String>& requestedUrls,
                          juce::String* error = nullptr);
    bool setModelSourceUrl (const juce::String& modelId,
                            const juce::String& url,
                            juce::String* error = nullptr);
    bool resetModelSourceUrl (const juce::String& modelId, juce::String* error = nullptr);
    bool resetAllModelSources (juce::String* error = nullptr);
    juce::String sourceUrlFor (const ModelInfo& info) const;
    bool hasCustomSource (const ModelInfo& info) const;

    /** Trims whitespace and lower-cases the scheme. */
    static juce::String normaliseModelSourceUrl (const juce::String& url);
    /** Accepts a well-formed http:// or https:// URL with a host. Rejects
        whitespace/control characters, unsupported schemes, missing hosts and
        invalid ports. */
    static bool isValidModelSourceUrl (const juce::String& url, juce::String* reason = nullptr);
    /** Checks a candidate weight file against the exact pinned byte size and
        SHA-256. Only a byte-identical copy of the catalog checkpoint is
        accepted; corrupt, truncated or different checkpoints fail closed. */
    static ModelFileValidation validateWeightFile (const juce::File& file, const ModelInfo& info);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace stemline
