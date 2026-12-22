#include "Engine/MixdownExporter.h"

#include "AppPaths.h"
#include "Engine/StemFiles.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace stemline::mixdown
{
namespace
{
    /** Characters that may decorate either end of a typed mix name without
        being part of it: whitespace, spaces and dots. */
    bool isMixNameEdgeDecoration (juce::juce_wchar character)
    {
        return character == '.' || juce::CharacterFunctions::isWhitespace (character);
    }

    constexpr const char* asciiLettersAndDigits = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

    juce::String stemLabel (const StemBuffer& stem)
    {
        return stem.label.isNotEmpty() ? stem.label : displayStemName (stem.id);
    }

    /** The cached WAV that backs a stem for individual-stem export. A loaded or
        written cache records the exact file it decoded in sourceFile; ensemble
        re-blends publish versioned stem names so the old generation is never
        overwritten, and export must follow that path rather than assume
        stems/<id>.wav. Synthetic/test caches that never set sourceFile keep the
        historical stems/<id>.wav fallback. A populated sourceFile is
        authoritative even if the file is missing, so export fails closed
        instead of silently copying a stale fixed-name stem from a previous
        generation.
    */
    juce::File cachedStemSourceFile (const juce::File& stemsDirectory, const StemBuffer& stem)
    {
        if (stem.sourceFile.getFullPathName().isNotEmpty())
            return stem.sourceFile;
        return stemsDirectory.getChildFile (stem.id + ".wav");
    }

    bool containsIgnoreCase (const juce::StringArray& values, const juce::String& value)
    {
        for (const auto& entry : values)
            if (entry.equalsIgnoreCase (value))
                return true;
        return false;
    }

    /** Checks everything renderToBuffer relies on, without writing samples. */
    bool checkRenderable (const RenderCache& cache, const Recipe& recipe, juce::String& error)
    {
        if (cache.frameCount <= 0 || cache.numChannels <= 0 || cache.sampleRate <= 0.0)
        {
            error = "The separated result has no usable audio to mix.";
            return false;
        }
        if (cache.frameCount > std::numeric_limits<int>::max())
        {
            error = "The clip is too long to mix in memory.";
            return false;
        }
        if (recipe.stemIds.isEmpty())
        {
            error = "Choose at least one stem to include in the mix.";
            return false;
        }

        juce::StringArray seen;
        for (const auto& requestedId : recipe.stemIds)
        {
            const auto id = requestedId.trim().toLowerCase();
            if (id.isEmpty())
            {
                error = "The mix includes an empty stem choice.";
                return false;
            }
            if (containsIgnoreCase (seen, id))
            {
                error = "'" + displayStemName (id) + "' is included more than once in the mix.";
                return false;
            }
            seen.add (id);

            const auto* stem = cache.findStem (id);
            if (stem == nullptr)
            {
                error = "'" + displayStemName (id) + "' is not part of this separated result.";
                return false;
            }
            if (stem->audio.getNumChannels() <= 0
                || stem->audio.getNumSamples() < cache.frameCount)
            {
                error = "The cached '" + stemLabel (*stem) + "' stem is incomplete.";
                return false;
            }
        }
        return true;
    }

    bool validateRecipeForFile (const RenderCache& cache, const Recipe& recipe, juce::String& error)
    {
        if (const auto nameProblem = mixNameError (recipe.name); nameProblem.isNotEmpty())
        {
            error = nameProblem;
            return false;
        }
        return checkRenderable (cache, recipe, error);
    }

    /** Adds every included stem's samples [start, start + count) into block. */
    void sumIntoBlock (const RenderCache& cache,
                       const Recipe& recipe,
                       juce::int64 start,
                       int count,
                       juce::AudioBuffer<float>& block)
    {
        block.clear();
        const auto channels = cache.numChannels;
        const auto frameOffset = static_cast<int> (start);
        for (const auto& requestedId : recipe.stemIds)
        {
            const auto* stem = cache.findStem (requestedId.trim().toLowerCase());
            if (stem == nullptr)
                continue;
            const auto stemChannels = stem->audio.getNumChannels();
            for (int channel = 0; channel < channels; ++channel)
                block.addFrom (channel, 0, stem->audio, channel % stemChannels, frameOffset, count, 1.0f);
        }
    }
}

juce::String stemlessName (const juce::String& rawStemId, const juce::String& rawLabel)
{
    const auto stemId = rawStemId.trim().toLowerCase();
    const auto label = rawLabel.isNotEmpty() ? rawLabel : displayStemName (stemId);
    if (stemId == "vocals") return "Vocalless";
    if (stemId == "drums")  return "Drumless";
    if (stemId == "bass")   return "Bassless";
    if (stemId == "other")  return "Otherless";
    if (stemId == "guitar") return "Guitarless";
    if (stemId == "piano")  return "Pianoless";
    if (stemId == "kick")   return "Kickless";
    if (stemId == "snare")  return "Snareless";
    if (stemId == "toms")   return "Tomless";
    if (stemId == "hh")     return "Hi-Hatless";
    if (stemId == "ride")   return "Rideless";
    if (stemId == "crash")  return "Crashless";
    if (stemId == "noise")  return "Noiseless";
    return "No " + label;
}

juce::String normaliseMixName (const juce::String& rawName)
{
    // Walk code points rather than bytes so non-ASCII names are trimmed
    // without ever splitting a UTF-8 sequence.
    auto start = rawName.getCharPointer();
    auto end = start.findTerminatingNull();
    while (start < end && isMixNameEdgeDecoration (*start))
        ++start;
    while (end > start)
    {
        auto previous = end;
        --previous;
        if (! isMixNameEdgeDecoration (*previous))
            break;
        end = previous;
    }
    return juce::String (start, end);
}

juce::String mixNameError (const juce::String& rawName)
{
    const auto name = normaliseMixName (rawName);
    if (name.isEmpty())
        return rawName.trim().isEmpty()
                   ? juce::String ("Give the mix a name.")
                   : juce::String ("The mix name needs at least one letter or digit to form a file name.");

    // safeFileComponent() only keeps ASCII letters/digits and " _-().", so a
    // letter or digit in the sanitised component is necessarily ASCII. This
    // rejects punctuation-only names ("///", "---", "()") and names written
    // only in non-Latin scripts while still accepting accented Latin names
    // such as "Cafe" with an acute accent plus ASCII letters.
    const auto fileComponent = stemfiles::safeFileComponent (name, {});
    if (! fileComponent.containsAnyOf (asciiLettersAndDigits))
        return "The mix name needs at least one letter or digit to form a file name.";

    return {};
}

juce::String defaultMixName (const RenderCache& cache, const juce::StringArray& includedStemIds)
{
    juce::StringArray includedLabels;
    juce::StringArray excludedLabels;
    juce::StringArray excludedIds;

    for (const auto& stem : cache.stems)
    {
        if (containsIgnoreCase (includedStemIds, stem.id))
            includedLabels.add (stemLabel (stem));
        else
        {
            excludedIds.add (stem.id);
            excludedLabels.add (stemLabel (stem));
        }
    }

    if (includedLabels.isEmpty())
        return "Empty Mix";
    if (excludedLabels.isEmpty())
        return "Full Mix";
    if (includedLabels.size() == 1)
        return includedLabels[0] + " Only";
    if (excludedLabels.size() == 1)
        return stemlessName (excludedIds[0], excludedLabels[0]);
    return "No " + excludedLabels.joinIntoString (" + ");
}

juce::String outputFileName (const juce::String& clipName, const juce::String& mixName)
{
    return stemfiles::stemWavFileName (clipName, normaliseMixName (mixName));
}

bool validateRecipe (const RenderCache& cache, Recipe& recipe, juce::String& error)
{
    // Validate the name as typed so the error can distinguish a blank name
    // from a dot-only one, then commit the canonical name only after the whole
    // recipe validated. A rejected mix is left exactly as the caller typed it.
    if (! validateRecipeForFile (cache, recipe, error))
        return false;
    recipe.name = normaliseMixName (recipe.name);
    error.clear();
    return true;
}

bool validateRecipe (const RenderCache& cache, const Recipe& recipe, juce::String& error)
{
    if (! validateRecipeForFile (cache, recipe, error))
        return false;
    error.clear();
    return true;
}

bool renderToBuffer (const RenderCache& cache,
                     const Recipe& recipe,
                     juce::AudioBuffer<float>& destination,
                     float& peak,
                     juce::String& error)
{
    if (! validateRecipe (cache, recipe, error))
        return false;

    const auto frames = static_cast<int> (cache.frameCount);
    destination.setSize (cache.numChannels, frames, false, false, true);
    destination.clear();
    // Sum in recipe order, exactly like the streaming WAV renderer, so the
    // in-memory and on-disk results are bit-identical for any stem ordering.
    for (const auto& requestedId : recipe.stemIds)
    {
        const auto* stem = cache.findStem (requestedId.trim().toLowerCase());
        if (stem == nullptr)
            continue;
        const auto stemChannels = stem->audio.getNumChannels();
        for (int channel = 0; channel < cache.numChannels; ++channel)
            destination.addFrom (channel, 0, stem->audio, channel % stemChannels, 0, frames, 1.0f);
    }

    peak = 0.0f;
    for (int channel = 0; channel < cache.numChannels; ++channel)
        peak = juce::jmax (peak, destination.getMagnitude (channel, 0, frames));
    error.clear();
    return true;
}

bool renderToWav (const RenderCache& cache,
                  const Recipe& recipe,
                  const juce::File& targetFile,
                  RenderInfo& info,
                  juce::String& error)
{
    if (! validateRecipe (cache, recipe, error))
        return false;
    if (targetFile == juce::File())
    {
        error = "No destination file was given for the mix.";
        return false;
    }

    const auto parent = targetFile.getParentDirectory();
    if (! parent.isDirectory() && ! parent.createDirectory())
    {
        error = "Could not create the mix folder " + parent.getFullPathName();
        return false;
    }

    // A partial or failed render must never look like a finished export.
    const auto temporary = parent.getChildFile ("." + targetFile.getFileName() + "."
                                                + juce::Uuid().toString() + ".part");
    const auto cleanup = [&temporary]
    {
        if (temporary.existsAsFile())
            temporary.deleteFile();
    };

    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> stream (temporary.createOutputStream().release());
    if (stream == nullptr)
    {
        error = "Could not open " + temporary.getFullPathName() + " for writing.";
        return false;
    }

    auto options = juce::AudioFormatWriterOptions {}
                       .withSampleRate (cache.sampleRate)
                       .withNumChannels (cache.numChannels)
                       .withBitsPerSample (32)
                       .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint);
    auto writer = wav.createWriterFor (stream, options);
    if (writer == nullptr)
    {
        stream.reset();
        cleanup();
        error = "Could not create the float WAV for " + targetFile.getFileName();
        return false;
    }

    constexpr int blockFrames = 16384;
    juce::AudioBuffer<float> block (cache.numChannels, juce::jmin (blockFrames, static_cast<int> (cache.frameCount)));
    auto peak = 0.0f;
    for (juce::int64 start = 0; start < cache.frameCount; start += blockFrames)
    {
        const auto count = static_cast<int> (juce::jmin<juce::int64> (blockFrames, cache.frameCount - start));
        sumIntoBlock (cache, recipe, start, count, block);
        for (int channel = 0; channel < cache.numChannels; ++channel)
        {
            const auto* samples = block.getReadPointer (channel);
            for (int frame = 0; frame < count; ++frame)
            {
                const auto value = samples[frame];
                if (! std::isfinite (value))
                {
                    writer.reset();
                    stream.reset();
                    cleanup();
                    error = "The mix contains a non-finite sample and was not exported.";
                    return false;
                }
                peak = juce::jmax (peak, std::abs (value));
            }
        }
        if (! writer->writeFromAudioSampleBuffer (block, 0, count))
        {
            writer.reset();
            stream.reset();
            cleanup();
            error = "Could not write the mixed audio to " + targetFile.getFullPathName();
            return false;
        }
    }

    writer->flush();
    writer.reset();
    stream.reset();

    if (targetFile.existsAsFile() && ! targetFile.deleteFile())
    {
        cleanup();
        error = "Could not replace existing export " + targetFile.getFullPathName();
        return false;
    }
    if (! temporary.moveFileTo (targetFile))
    {
        cleanup();
        error = "Could not finalise the mix file " + targetFile.getFullPathName();
        return false;
    }

    info.peak = peak;
    info.sampleRate = cache.sampleRate;
    info.numChannels = cache.numChannels;
    info.frameCount = cache.frameCount;
    error.clear();
    return true;
}

bool exportMixdownsTo (const RenderCache& cache,
                       const juce::File& destinationDirectory,
                       const juce::String& clipName,
                       const std::vector<Recipe>& recipes,
                       bool includeIndividualStems,
                       std::vector<RenderedMixdown>& exported,
                       int& stemsExported,
                       juce::String& error)
{
    exported.clear();
    stemsExported = 0;

    if (cache.stems.empty() || cache.frameCount <= 0 || cache.numChannels <= 0)
    {
        error = "There are no separated stems to export yet.";
        return false;
    }
    if (! includeIndividualStems && recipes.empty())
    {
        error = "Choose at least one stem or custom mix to export.";
        return false;
    }
    if (cache.jobDir.isEmpty() || ! juce::File::isAbsolutePath (cache.jobDir))
    {
        error = "The cached result has no job folder to prepare mix exports from.";
        return false;
    }

    const auto jobDir = juce::File (cache.jobDir);
    const auto stemsDirectory = jobDir.getChildFile ("stems");
    const auto dropDirectory = jobDir.getChildFile ("drop");
    const auto exportsDirectory = jobDir.getChildFile ("exports");

    // Validate names and destinations before touching any file.
    juce::StringArray plannedNames;
    const auto reserveName = [&plannedNames, &error] (const juce::String& fileName) -> bool
    {
        if (containsIgnoreCase (plannedNames, fileName))
        {
            error = "Two exported files would both be named \"" + fileName + "\". Rename the mix or turn off individual stems.";
            return false;
        }
        plannedNames.add (fileName);
        return true;
    };

    if (includeIndividualStems)
    {
        for (const auto& stem : cache.stems)
        {
            const auto source = cachedStemSourceFile (stemsDirectory, stem);
            if (! source.existsAsFile())
            {
                error = "A cached stem is missing: " + source.getFullPathName();
                return false;
            }
            if (! reserveName (stemfiles::stemWavFileName (clipName, stemLabel (stem))))
                return false;
        }
    }

    struct NormalisedRecipe
    {
        Recipe recipe;
        juce::String fileName;
        juce::String safeId;
        juce::File cachedFile;
    };
    std::vector<NormalisedRecipe> plan;
    juce::StringArray usedIds;
    for (const auto& input : recipes)
    {
        NormalisedRecipe entry;
        entry.recipe = input;
        entry.recipe.id = input.id.trim();
        // recipe.name stays as typed for validation; validateRecipe() below
        // commits the canonical name that the recipe keeps and that every
        // cached, dropped and exported file is called.
        entry.safeId = stemfiles::safeFileComponent (entry.recipe.id, {});
        if (entry.safeId.isEmpty() || entry.safeId != entry.recipe.id)
        {
            error = "A mix has an invalid internal identifier.";
            return false;
        }
        if (containsIgnoreCase (usedIds, entry.safeId))
        {
            error = "The same mix was listed more than once in the export.";
            return false;
        }
        usedIds.add (entry.safeId);

        if (! validateRecipe (cache, entry.recipe, error))
            return false;
        entry.fileName = outputFileName (clipName, entry.recipe.name);
        if (! reserveName (entry.fileName))
            return false;
        entry.recipe.stemIds = juce::StringArray();
        for (const auto& requestedId : input.stemIds)
            entry.recipe.stemIds.add (requestedId.trim().toLowerCase());
        entry.cachedFile = exportsDirectory.getChildFile (entry.safeId).getChildFile (entry.fileName);
        plan.push_back (std::move (entry));
    }

    // The plan is complete and valid. Only now touch the chosen folder, so a
    // rejected name or collision leaves it exactly as it was (or absent).
    if (! destinationDirectory.isDirectory() && ! destinationDirectory.createDirectory())
    {
        error = "Could not open the export folder " + destinationDirectory.getFullPathName();
        return false;
    }

    std::vector<RenderedMixdown> completed;
    completed.reserve (plan.size());

    // Render each mix into the job cache first. The canonical file is
    // independent of the chosen export folder, so dragging keeps working even
    // if that folder is later moved or unmounted.
    for (auto& entry : plan)
    {
        RenderInfo info;
        if (! renderToWav (cache, entry.recipe, entry.cachedFile, info, error))
            return false;

        RenderedMixdown record;
        record.recipe = entry.recipe;
        record.cachedFile = entry.cachedFile;
        record.info = info;
        record.exportedFile = destinationDirectory.getChildFile (entry.fileName);
        if (! stemfiles::prepareStemDropFile (entry.cachedFile,
                                              dropDirectory,
                                              clipName,
                                              entry.recipe.name,
                                              record.dropFile,
                                              error))
        {
            return false;
        }
        if (! record.exportedFile.existsAsFile() || record.exportedFile != entry.cachedFile)
        {
            if (record.exportedFile.existsAsFile() && ! record.exportedFile.deleteFile())
            {
                error = "Could not replace existing export " + record.exportedFile.getFullPathName();
                return false;
            }
            if (! entry.cachedFile.copyFileTo (record.exportedFile))
            {
                error = "Could not copy " + entry.fileName + " to " + destinationDirectory.getFullPathName();
                return false;
            }
        }
        completed.push_back (std::move (record));
    }

    int copiedStems = 0;
    if (includeIndividualStems)
    {
        for (const auto& stem : cache.stems)
        {
            const auto source = cachedStemSourceFile (stemsDirectory, stem);
            const auto target = destinationDirectory.getChildFile (stemfiles::stemWavFileName (clipName, stemLabel (stem)));
            if (target.existsAsFile() && target == source)
            {
                ++copiedStems;
                continue;
            }
            if (target.existsAsFile() && ! target.deleteFile())
            {
                error = "Could not replace existing export " + target.getFullPathName();
                return false;
            }
            if (! source.copyFileTo (target))
            {
                error = "Could not copy " + source.getFileName() + " to " + destinationDirectory.getFullPathName();
                return false;
            }
            ++copiedStems;
        }
    }

    exported = std::move (completed);
    stemsExported = copiedStems;
    error.clear();
    return true;
}
}
