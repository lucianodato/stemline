#include "ModelCatalog.h"
#include "JsonUtils.h"

#include "StemlineResources.h"

#include <algorithm>

namespace stemline
{
namespace
{
    std::vector<juce::String> readStringArray (const juce::var& value)
    {
        std::vector<juce::String> result;
        if (auto* array = value.getArray())
            for (const auto& item : *array)
                result.push_back (item.toString());
        return result;
    }
}

juce::String ModelInfo::sizeLabel() const
{
    constexpr juce::int64 mb = 1024LL * 1024LL;
    if (weightSizeBytes >= 1000LL * 1000LL * 1000LL)
        return juce::String (weightSizeBytes / (1024.0 * 1024.0 * 1024.0), 1) + " GB";
    if (weightSizeBytes <= 0)
        return "-";
    return juce::String ((weightSizeBytes + mb / 2) / mb) + " MB";
}

const std::vector<ModelGroup>& ModelCatalog::groups()
{
    static const auto groups = []() -> std::vector<ModelGroup>
    {
        std::vector<ModelGroup> result;
        const auto text = juce::String::fromUTF8 (reinterpret_cast<const char*> (StemlineResources::models_json),
                                                  StemlineResources::models_jsonSize);
        const auto root = juce::JSON::parse (text);
        const auto* array = json::prop (root, "groups", {}).getArray();
        if (array == nullptr)
        {
            jassertfalse;
            return result;
        }
        for (const auto& item : *array)
        {
            ModelGroup group;
            group.id = json::prop (item, "id", {}).toString();
            group.name = json::prop (item, "name", {}).toString();
            group.description = json::prop (item, "description", {}).toString();
            if (group.id.isNotEmpty() && group.name.isNotEmpty())
                result.push_back (std::move (group));
        }
        return result;
    }();
    return groups;
}

const std::vector<ModelInfo>& ModelCatalog::all()
{
    static const auto models = []() -> std::vector<ModelInfo>
    {
        std::vector<ModelInfo> result;
        const auto text = juce::String::fromUTF8 (reinterpret_cast<const char*> (StemlineResources::models_json),
                                                  StemlineResources::models_jsonSize);
        const auto root = juce::JSON::parse (text);
        const auto* array = json::prop (root, "models", {}).getArray();
        if (array == nullptr)
        {
            jassertfalse;
            return result;
        }

        for (const auto& item : *array)
        {
            ModelInfo info;
            info.id = json::prop (item, "id", {}).toString();
            info.name = json::prop (item, "name", {}).toString();
            info.tagline = json::prop (item, "tagline", {}).toString();
            info.family = json::prop (item, "family", {}).toString();
            info.architecture = json::prop (item, "architecture", {}).toString();
            info.groupId = json::prop (item, "group", {}).toString();
            info.speedLabel = json::prop (item, "speedLabel", {}).toString();
            info.qualityLabel = json::prop (item, "qualityLabel", {}).toString();
            info.stemIds = readStringArray (json::prop (item, "stemIds", {}));
            info.weightFilename = json::prop (item, "weightFilename", {}).toString();
            info.weightUrl = json::prop (item, "weightUrl", {}).toString();
            info.weightSizeBytes = static_cast<juce::int64> (json::prop (item, "weightSizeBytes", 0));
            info.weightSha256 = json::prop (item, "weightSha256", {}).toString();
            info.configAsset = json::prop (item, "configAsset", {}).toString();
            info.sourceUrl = json::prop (item, "sourceUrl", {}).toString();
            info.licenseLabel = json::prop (item, "licenseLabel", {}).toString();
            info.licenseUrl = json::prop (item, "licenseUrl", {}).toString();
            info.recommended = static_cast<bool> (json::prop (item, "recommended", false));
            info.bigshifts = juce::jmax (1, static_cast<int> (json::prop (item, "bigshifts", 1)));
            if (info.id.isNotEmpty() && info.weightFilename.isNotEmpty() && info.weightUrl.isNotEmpty()
                && ModelCatalog::findGroup (info.groupId) != nullptr)
                result.push_back (std::move (info));
        }
        return result;
    }();
    return models;
}

const ModelGroup* ModelCatalog::findGroup (const juce::String& id)
{
    for (const auto& group : groups())
        if (group.id == id)
            return &group;
    return nullptr;
}

const ModelInfo* ModelCatalog::find (const juce::String& id)
{
    for (const auto& model : all())
        if (model.id == id)
            return &model;
    return nullptr;
}

std::vector<const ModelInfo*> ModelCatalog::modelsInGroup (const juce::String& groupId)
{
    std::vector<const ModelInfo*> result;
    for (const auto& model : all())
        if (model.groupId == groupId)
            result.push_back (&model);
    return result;
}

const ModelInfo* ModelCatalog::recommended()
{
    const auto& models = all();
    if (models.empty())
        return nullptr;
    for (const auto& model : models)
        if (model.recommended)
            return &model;
    return &models.front();
}

bool ModelCatalog::isEnsembleEligible (const ModelInfo& info)
{
    const auto hasStem = [&info] (const char* id)
    {
        return std::find (info.stemIds.begin(), info.stemIds.end(), juce::String (id)) != info.stemIds.end();
    };
    return info.stemIds.size() == 4
        && hasStem ("vocals") && hasStem ("drums") && hasStem ("bass") && hasStem ("other");
}

std::vector<const ModelInfo*> ModelCatalog::ensembleModels()
{
    std::vector<const ModelInfo*> result;
    for (const auto& model : all())
        if (isEnsembleEligible (model))
            result.push_back (&model);
    return result;
}

std::vector<const ModelInfo*> ModelCatalog::ensembleModelsInGroup (const juce::String& groupId)
{
    std::vector<const ModelInfo*> result;
    for (const auto* model : ensembleModels())
        if (model->groupId == groupId)
            result.push_back (model);
    return result;
}

bool ModelCatalog::groupSupportsEnsemble (const juce::String& groupId)
{
    return ensembleModelsInGroup (groupId).size() >= 2;
}

bool ModelCatalog::configData (const juce::String& assetName, const char*& data, int& size)
{
    if (assetName == "htdemucs_4_yaml")
    {
        data = reinterpret_cast<const char*> (StemlineResources::htdemucs_4_yaml);
        size = StemlineResources::htdemucs_4_yamlSize;
        return true;
    }
    if (assetName == "scnet_small_yaml")
    {
        data = reinterpret_cast<const char*> (StemlineResources::scnet_small_yaml);
        size = StemlineResources::scnet_small_yamlSize;
        return true;
    }
    if (assetName == "bs_roformer_vocals_yaml")
    {
        data = reinterpret_cast<const char*> (StemlineResources::bs_roformer_vocals_yaml);
        size = StemlineResources::bs_roformer_vocals_yamlSize;
        return true;
    }
    if (assetName == "bs_roformer_4_yaml")
    {
        data = reinterpret_cast<const char*> (StemlineResources::bs_roformer_4_yaml);
        size = StemlineResources::bs_roformer_4_yamlSize;
        return true;
    }
    if (assetName == "mdx23c_drumsep_yaml")
    {
        data = reinterpret_cast<const char*> (StemlineResources::mdx23c_drumsep_yaml);
        size = StemlineResources::mdx23c_drumsep_yamlSize;
        return true;
    }
    if (assetName == "melband_dereverb_yaml")
    {
        data = reinterpret_cast<const char*> (StemlineResources::melband_dereverb_yaml);
        size = StemlineResources::melband_dereverb_yamlSize;
        return true;
    }
    if (assetName == "melband_denoise_yaml")
    {
        data = reinterpret_cast<const char*> (StemlineResources::melband_denoise_yaml);
        size = StemlineResources::melband_denoise_yamlSize;
        return true;
    }
    return false;
}
} // namespace stemline
