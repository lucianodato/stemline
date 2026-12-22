#pragma once

#include <juce_core/juce_core.h>
#include <vector>

namespace stemline
{
/** A user-facing family of models. Groups are ordered as they appear in the
    catalog and drive the toolbar's primary navigation. A group only offers
    Ensemble when at least two of its models are ensemble-eligible.
*/
struct ModelGroup
{
    juce::String id;
    juce::String name;
    juce::String description;
};

struct ModelInfo
{
    juce::String id;
    juce::String name;
    juce::String tagline;
    juce::String family;
    juce::String architecture;
    juce::String groupId;
    juce::String speedLabel;
    juce::String qualityLabel;
    std::vector<juce::String> stemIds;
    juce::String weightFilename;
    juce::String weightUrl;
    juce::int64 weightSizeBytes = 0;
    juce::String weightSha256;
    juce::String configAsset;
    juce::String sourceUrl;
    juce::String licenseLabel;
    juce::String licenseUrl;
    bool recommended = false;
    int bigshifts = 1;

    juce::String sizeLabel() const;
};

class ModelCatalog
{
public:
    static const std::vector<ModelInfo>& all();
    static const std::vector<ModelGroup>& groups();
    static const ModelInfo* find (const juce::String& id);
    static const ModelGroup* findGroup (const juce::String& id);
    static const ModelInfo* recommended();
    static std::vector<const ModelInfo*> modelsInGroup (const juce::String& groupId);

    /** Ensemble blends matching stems across models, so only models that
        produce the complete four-stem layout (vocals, drums, bass, other) are
        eligible. Two-stem specialists such as BS-RoFormer Vocals, the
        six-component MDX23C DrumSep model and the MelBand restoration
        utilities stay solo.
    */
    static bool isEnsembleEligible (const ModelInfo& info);
    static std::vector<const ModelInfo*> ensembleModels();
    /** Ensemble-eligible models that belong to one group. */
    static std::vector<const ModelInfo*> ensembleModelsInGroup (const juce::String& groupId);
    /** True when a group has at least two models that can be blended together.
        Today this is true only for the 4-stem group; Vocals and Drums have a
        single specialist and Utils holds two solo restoration models with
        different stem layouts.
    */
    static bool groupSupportsEnsemble (const juce::String& groupId);

    /** Returns the address and size of an embedded, pinned YAML config. */
    static bool configData (const juce::String& assetName, const char*& data, int& size);
};
} // namespace stemline
