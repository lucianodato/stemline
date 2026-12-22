#pragma once

#include "Engine/MixdownExporter.h"

#include <vector>

namespace stemline::mixdown
{
/** In-memory library of mixes rendered for the current cache generation.

    Records are cheap handles to cached/drop WAV files. The library is
    deliberately resilient per record rather than all-or-nothing: a single
    missing or damaged record must never hide the remaining READY rows.

    Generation is monotonic. A newer cache generation supersedes every record
    from an older one (the old files are left on disk, but no longer listed),
    and a stale request for an older generation never clears newer records.
*/
class RenderedMixdownLibrary
{
public:
    /** Returns the usable records for cacheGeneration.

        - A newer cacheGeneration supersedes and drops all older records
          silently; an older (stale) cacheGeneration returns no records and
          leaves the library untouched.
        - A record whose drop link is missing but whose cached file still
          exists is repaired through stemfiles::prepareStemDropFile. If the
          repair fails, the record is kept because its cached file is still
          usable.
        - A record with either a cached or a drop file remains usable.
        - Only a record for which both files are gone is pruned.
        - Non-empty recipe names (falling back to the recipe id) are used in
          notices.

        notice is cleared on entry and left empty when nothing was pruned,
        repaired or failed to repair. Otherwise it receives user-facing
        sentences:

            Saved mix "Drumless" was removed because its cached and drag files are both missing.
            Saved mixes "Drumless", "Bassless" were removed because their cached and drag files are both missing.
            Recreated drag file for "Drumless".
            Recreated drag files for "Drumless", "Bassless".
            Could not recreate the drag file for "Drumless"; export the mix again to restore dragging.
    */
    std::vector<RenderedMixdown> get (juce::uint64 cacheGeneration,
                                      const juce::String& clipName,
                                      juce::String* notice = nullptr);

    /** Adds or replaces freshly rendered records for cacheGeneration.

        A record replaces the stored record with the same recipe id; other
        records for the same generation are kept. A newer generation starts a
        fresh library. A stale generation never replaces newer records and
        never promotes its passed records.
    */
    void store (juce::uint64 cacheGeneration,
                const std::vector<RenderedMixdown>& fresh);

    /** Removes one record and its cached/drop files; returns false when no
        such stored record exists for cacheGeneration.

        Only the record's own files are deleted, even when one of them is
        already missing. A path still referenced by another stored record is
        left alone, as are unrelated files and other READY rows. The
        per-recipe cache directory is removed only when it is a dedicated
        <job>/exports/<recipe id> directory that is empty after removing the
        cached file. Files in a folder the user chose for export are never
        touched. A stale cacheGeneration returns false without changing the
        library; a newer one supersedes old records silently and returns false.
    */
    bool remove (juce::uint64 cacheGeneration,
                 const juce::String& clipName,
                 const juce::String& recipeId);

    bool empty() const noexcept { return records.empty(); }
    std::size_t size() const noexcept { return records.size(); }

private:
    juce::uint64 generation = 0;
    std::vector<RenderedMixdown> records;
};
}
