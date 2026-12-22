#include "Engine/RenderedMixdownLibrary.h"

#include "Engine/StemFiles.h"

#include <algorithm>

namespace stemline::mixdown
{
namespace
{
    bool isNonEmptyFile (const juce::File& file)
    {
        return file != juce::File() && file.existsAsFile();
    }

    juce::String displayName (const RenderedMixdown& record)
    {
        return record.recipe.name.isNotEmpty() ? record.recipe.name : record.recipe.id;
    }

    juce::String quotedList (const juce::StringArray& names)
    {
        juce::StringArray quoted;
        quoted.ensureStorageAllocated (names.size());
        for (const auto& name : names)
            quoted.add ("\"" + name + "\"");
        return quoted.joinIntoString (", ");
    }

    /** The folder a missing drag link is recreated in.

        Normally that is the folder recorded in dropFile. For records that do
        not carry a drop path, derive <job>/drop from the canonical
        <job>/exports/<recipe id>/<file> cache layout used by the exporter.
    */
    juce::File dropDirectoryFor (const RenderedMixdown& record)
    {
        if (record.dropFile != juce::File())
            return record.dropFile.getParentDirectory();

        const auto recipeDirectory = record.cachedFile.getParentDirectory();
        const auto exportsDirectory = recipeDirectory.getParentDirectory();
        if (exportsDirectory.getFileName() == "exports"
            && exportsDirectory.getParentDirectory() != exportsDirectory)
            return exportsDirectory.getParentDirectory().getChildFile ("drop");
        return juce::File();
    }
}

std::vector<RenderedMixdown> RenderedMixdownLibrary::get (juce::uint64 cacheGeneration,
                                                          const juce::String& clipName,
                                                          juce::String* notice)
{
    if (notice != nullptr)
        notice->clear();

    // A stale request must never clear records belonging to a newer cache.
    if (cacheGeneration < generation)
        return {};

    if (cacheGeneration != generation)
    {
        // A fresh separation or ensemble re-blend supersedes every old record
        // silently. The old files stay on disk for the job-folder lifecycle.
        records.clear();
        generation = cacheGeneration;
    }

    std::vector<RenderedMixdown> usable;
    usable.reserve (records.size());
    juce::StringArray prunedNames;
    juce::StringArray repairedNames;
    juce::StringArray failedRepairNames;

    for (auto record : records)
    {
        if (! isNonEmptyFile (record.dropFile) && isNonEmptyFile (record.cachedFile))
        {
            // The cached WAV is still there, so the drag link can be restored.
            juce::File repaired;
            juce::String repairError;
            const auto dropDirectory = dropDirectoryFor (record);
            if (dropDirectory != juce::File()
                && stemfiles::prepareStemDropFile (record.cachedFile,
                                                   dropDirectory,
                                                   clipName,
                                                   record.recipe.name,
                                                   repaired,
                                                   repairError)
                && repaired.existsAsFile())
            {
                record.dropFile = repaired;
                repairedNames.add (displayName (record));
            }
            else
            {
                // Keep the row: its cached file is still usable and can be
                // dragged again after the drag link problem is fixed.
                failedRepairNames.add (displayName (record));
            }
        }

        if (! isNonEmptyFile (record.dropFile) && ! isNonEmptyFile (record.cachedFile))
        {
            prunedNames.add (displayName (record));
            continue;
        }
        usable.push_back (std::move (record));
    }
    records = std::move (usable);

    if (notice != nullptr)
    {
        juce::StringArray parts;
        if (! prunedNames.isEmpty())
        {
            const auto single = prunedNames.size() == 1;
            parts.add ("Saved mix" + juce::String (single ? "" : "es") + " " + quotedList (prunedNames) + " "
                       + (single ? "was" : "were") + " removed because " + (single ? "its" : "their")
                       + " cached and drag files are both missing.");
        }
        if (! repairedNames.isEmpty())
            parts.add ("Recreated drag file" + juce::String (repairedNames.size() == 1 ? "" : "s") + " for "
                       + quotedList (repairedNames) + ".");
        if (! failedRepairNames.isEmpty())
        {
            const auto single = failedRepairNames.size() == 1;
            parts.add ("Could not recreate the drag file" + juce::String (single ? "" : "s") + " for "
                       + quotedList (failedRepairNames) + "; export " + (single ? "the mix" : "these mixes")
                       + " again to restore dragging.");
        }
        *notice = parts.joinIntoString (" ");
    }

    return records;
}

void RenderedMixdownLibrary::store (juce::uint64 cacheGeneration,
                                    const std::vector<RenderedMixdown>& fresh)
{
    // A late success from a superseded generation must not roll the library
    // back or promote records rendered from stale stems.
    if (cacheGeneration < generation)
        return;

    if (cacheGeneration != generation)
    {
        records.clear();
        generation = cacheGeneration;
    }

    for (const auto& record : fresh)
    {
        const auto existing = std::find_if (records.begin(), records.end(),
                                            [&record] (const RenderedMixdown& entry)
                                            {
                                                return entry.recipe.id == record.recipe.id;
                                            });
        if (existing != records.end())
            *existing = record;
        else
            records.push_back (record);
    }
}

bool RenderedMixdownLibrary::remove (juce::uint64 cacheGeneration,
                                     const juce::String& clipName,
                                     const juce::String& recipeId)
{
    juce::ignoreUnused (clipName);

    if (cacheGeneration < generation)
        return false;

    if (cacheGeneration != generation)
    {
        // A newer cache has already superseded these records. They are no
        // longer listed; their files belong to the old generation and are not
        // deleted through an old recipe id.
        records.clear();
        generation = cacheGeneration;
        return false;
    }

    const auto found = std::find_if (records.begin(), records.end(),
                                     [&recipeId] (const RenderedMixdown& entry)
                                     {
                                         return entry.recipe.id == recipeId;
                                     });
    if (found == records.end())
        return false;

    const auto record = *found;
    records.erase (found);

    const auto referencedByOtherRecord = [this] (const juce::File& file)
    {
        if (file == juce::File())
            return false;
        return std::any_of (records.begin(), records.end(),
                            [&file] (const RenderedMixdown& entry)
                            {
                                return entry.dropFile == file || entry.cachedFile == file;
                            });
    };
    const auto containsOtherRecord = [this] (const juce::File& directory)
    {
        if (directory == juce::File())
            return false;
        return std::any_of (records.begin(), records.end(),
                            [&directory] (const RenderedMixdown& entry)
                            {
                                return (entry.cachedFile != juce::File() && entry.cachedFile.isAChildOf (directory))
                                    || (entry.dropFile != juce::File() && entry.dropFile.isAChildOf (directory));
                            });
    };

    // Delete only this record's own files. A path another READY row still
    // points at (for example a shared friendly-named drop file) is kept.
    if (record.dropFile != juce::File() && ! referencedByOtherRecord (record.dropFile))
        record.dropFile.deleteFile();

    if (record.cachedFile != juce::File() && ! referencedByOtherRecord (record.cachedFile))
        record.cachedFile.deleteFile();

    // Remove the dedicated per-recipe cache folder only when it is empty after
    // the cached file is gone. The job root, the shared drop folder and any
    // folder holding other records or unrelated files are left untouched.
    if (record.cachedFile != juce::File())
    {
        const auto recipeDirectory = record.cachedFile.getParentDirectory();
        const auto exportsDirectory = recipeDirectory.getParentDirectory();
        const auto dedicatedRecipeDirectory = recipeDirectory != juce::File()
            && exportsDirectory.getFileName() == "exports"
            && exportsDirectory.getParentDirectory() != exportsDirectory
            && recipeId.isNotEmpty()
            && recipeDirectory.getFileName() == recipeId;
        if (dedicatedRecipeDirectory
            && ! containsOtherRecord (recipeDirectory)
            && recipeDirectory.isDirectory()
            && recipeDirectory.findChildFiles (juce::File::findFilesAndDirectories, false).isEmpty())
            recipeDirectory.deleteRecursively();
    }

    return true;
}
}
