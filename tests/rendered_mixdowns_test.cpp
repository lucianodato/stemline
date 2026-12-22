// Native unit tests for the READY mixdown library: multiple records and
// replacement by recipe id, per-record partial repair, pruning only when both
// cached and drop files are gone, repair-failure retention, generation
// supersession, exact user-facing notices and targeted removal.

#include "Engine/RenderedMixdownLibrary.h"
#include "Engine/StemFiles.h"

#include <juce_events/juce_events.h>

#include <cstdio>

using namespace stemline;
using namespace stemline::mixdown;

namespace
{
int failures = 0;
int checks = 0;

#define CHECK(condition)                                                                                    \
    do                                                                                                      \
    {                                                                                                       \
        ++checks;                                                                                           \
        if (! (condition))                                                                                  \
        {                                                                                                   \
            std::fprintf (stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);                     \
            ++failures;                                                                                     \
        }                                                                                                   \
    } while (false)

juce::File makeRoot (const juce::String& label)
{
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-rendered-mixdowns-" + label + "-" + juce::Uuid().toString());
    root.createDirectory();
    return root;
}

RenderedMixdown makeRecord (const juce::File& root, const juce::String& clipName,
                            const juce::String& id, const juce::String& name)
{
    RenderedMixdown record;
    record.recipe.id = id;
    record.recipe.name = name;
    record.recipe.stemIds.add ("vocals");
    const auto exports = root.getChildFile ("exports").getChildFile (id);
    exports.createDirectory();
    const auto drop = root.getChildFile ("drop");
    drop.createDirectory();
    const auto fileName = stemfiles::stemWavFileName (clipName, name);
    record.cachedFile = exports.getChildFile (fileName);
    record.dropFile = drop.getChildFile (fileName);
    record.cachedFile.replaceWithText ("cached-" + id);
    record.dropFile.replaceWithText ("drop-" + id);
    return record;
}

// A clean store/get round trip with several records, replacement by recipe id
// and protection against a late store from a superseded generation.
void testMultipleRecordsAndReplacement()
{
    const auto root = makeRoot ("multi");
    RenderedMixdownLibrary library;
    auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
    auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
    auto c = makeRecord (root, "My Song", "mix-c", "Instrumental");
    library.store (7, { a, b, c });
    CHECK (library.size() == 3);

    juce::String notice = "stale notice";
    auto rows = library.get (7, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (rows[0].recipe.id == "mix-a" && rows[1].recipe.id == "mix-b" && rows[2].recipe.id == "mix-c");
    CHECK (rows[0].recipe.name == "Drumless" && rows[1].recipe.name == "Bassless" && rows[2].recipe.name == "Instrumental");
    CHECK (notice.isEmpty());
    CHECK (rows[0].dropFile.existsAsFile() && rows[0].cachedFile.existsAsFile());
    CHECK (rows[1].dropFile.existsAsFile() && rows[1].cachedFile.existsAsFile());
    CHECK (rows[2].dropFile.existsAsFile() && rows[2].cachedFile.existsAsFile());

    // Reading without a notice pointer still returns every usable row.
    rows = library.get (7, "My Song");
    CHECK (rows.size() == 3);

    // Re-exporting one recipe replaces that record by id; the others stay.
    auto a2 = makeRecord (root, "My Song", "mix-a", "No Drums");
    a2.recipe.stemIds = juce::StringArray ("vocals", "bass", "other");
    library.store (7, { a2 });
    CHECK (library.size() == 3);
    rows = library.get (7, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (rows[0].recipe.id == "mix-a");
    CHECK (rows[0].recipe.name == "No Drums");
    CHECK (rows[0].dropFile == a2.dropFile);
    CHECK (rows[0].cachedFile == a2.cachedFile);
    CHECK (rows[0].dropFile.existsAsFile());
    CHECK (rows[0].cachedFile.loadFileAsString() == "cached-mix-a");
    CHECK (rows[0].recipe.stemIds == a2.recipe.stemIds);
    CHECK (rows[1].recipe.id == "mix-b" && rows[2].recipe.id == "mix-c");
    CHECK (rows[1].dropFile.existsAsFile() && rows[1].cachedFile.existsAsFile());
    CHECK (notice.isEmpty());

    // A late store from a superseded generation cannot roll the library back.
    auto old = makeRecord (root, "My Song", "mix-old", "Old Blend");
    library.store (6, { old });
    CHECK (library.size() == 3);
    rows = library.get (7, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (rows[0].recipe.id == "mix-a" && rows[1].recipe.id == "mix-b" && rows[2].recipe.id == "mix-c");
    CHECK (notice.isEmpty());

    root.deleteRecursively();
}

// One record at a time loses a file: only the affected row changes, a missing
// drop link is recreated from the cached WAV, a drop-only row is retained, and
// a row is pruned only once both of its representatives are gone.
void testPartialRepairAndPartialMissing()
{
    const auto root = makeRoot ("partial");
    RenderedMixdownLibrary library;
    auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
    auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
    auto c = makeRecord (root, "My Song", "mix-c", "Instrumental");
    library.store (3, { a, b, c });

    juce::String notice;
    auto rows = library.get (3, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (notice.isEmpty());

    // Only A's drop link is gone: recreate it from A's cached WAV.
    CHECK (a.dropFile.deleteFile());
    CHECK (a.cachedFile.existsAsFile());
    rows = library.get (3, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (rows[0].recipe.id == "mix-a");
    CHECK (rows[0].dropFile.existsAsFile());
    CHECK (rows[0].dropFile == a.dropFile);
    CHECK (rows[0].dropFile.loadFileAsString() == "cached-mix-a");
    CHECK (notice == "Recreated drag file for \"Drumless\".");
    CHECK (rows[1].recipe.id == "mix-b" && rows[2].recipe.id == "mix-c");
    CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
    CHECK (c.dropFile.existsAsFile() && c.cachedFile.existsAsFile());
    CHECK (b.cachedFile.loadFileAsString() == "cached-mix-b");

    // The next read is clean: the repair is remembered and not repeated.
    rows = library.get (3, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (notice.isEmpty());

    // B loses its cached copy while the drop link remains: B stays usable and
    // is not reported; A and C are unaffected.
    CHECK (b.cachedFile.deleteFile());
    rows = library.get (3, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (rows[1].recipe.id == "mix-b");
    CHECK (rows[1].dropFile.existsAsFile());
    CHECK (rows[1].dropFile.loadFileAsString() == "drop-mix-b");
    CHECK (notice.isEmpty());
    CHECK (a.dropFile.existsAsFile() && a.cachedFile.existsAsFile());
    CHECK (c.dropFile.existsAsFile() && c.cachedFile.existsAsFile());

    // C loses both files: prune only C and name it in the notice.
    CHECK (c.dropFile.deleteFile());
    CHECK (c.cachedFile.deleteFile());
    rows = library.get (3, "My Song", &notice);
    CHECK (rows.size() == 2);
    CHECK (rows[0].recipe.id == "mix-a" && rows[1].recipe.id == "mix-b");
    CHECK (notice == "Saved mix \"Instrumental\" was removed because its cached and drag files are both missing.");
    CHECK (a.dropFile.existsAsFile() && a.cachedFile.existsAsFile());
    CHECK (b.dropFile.existsAsFile());
    CHECK (! c.cachedFile.existsAsFile() && ! c.dropFile.existsAsFile());

    // The pruned row is not reported again.
    rows = library.get (3, "My Song", &notice);
    CHECK (rows.size() == 2);
    CHECK (notice.isEmpty());

    // B now loses its drop link too. With both representatives gone B is
    // pruned, while A (still complete) remains READY.
    CHECK (b.dropFile.deleteFile());
    rows = library.get (3, "My Song", &notice);
    CHECK (rows.size() == 1);
    CHECK (rows[0].recipe.id == "mix-a");
    CHECK (notice == "Saved mix \"Bassless\" was removed because its cached and drag files are both missing.");
    CHECK (a.dropFile.existsAsFile() && a.cachedFile.existsAsFile());

    // A's drop link disappears again: it is still recreated from its cached WAV.
    CHECK (a.dropFile.deleteFile());
    rows = library.get (3, "My Song", &notice);
    CHECK (rows.size() == 1);
    CHECK (rows[0].dropFile.existsAsFile());
    CHECK (rows[0].dropFile.loadFileAsString() == "cached-mix-a");
    CHECK (notice == "Recreated drag file for \"Drumless\".");

    root.deleteRecursively();
}

// Several pruned and several repaired records in one read, and the exact
// order of notice sentences (pruned, then repaired, then failed repairs).
void testMultiplePrunedAndMultipleRepairedNotices()
{
    const auto root = makeRoot ("combined");
    RenderedMixdownLibrary library;
    auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
    auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
    auto c = makeRecord (root, "My Song", "mix-c", "Instrumental");
    library.store (4, { a, b, c });

    // A's drop link is repaired; B and C lost both files.
    CHECK (a.dropFile.deleteFile());
    CHECK (b.dropFile.deleteFile());
    CHECK (b.cachedFile.deleteFile());
    CHECK (c.dropFile.deleteFile());
    CHECK (c.cachedFile.deleteFile());
    juce::String notice;
    auto rows = library.get (4, "My Song", &notice);
    CHECK (rows.size() == 1);
    CHECK (rows[0].recipe.id == "mix-a");
    CHECK (rows[0].dropFile.existsAsFile());
    CHECK (rows[0].dropFile.loadFileAsString() == "cached-mix-a");
    CHECK (notice == "Saved mixes \"Bassless\", \"Instrumental\" were removed because their cached and drag files are both missing. Recreated drag file for \"Drumless\".");

    // Two records repaired in one read, while A stays complete.
    auto d = makeRecord (root, "My Song", "mix-d", "Vocals Only");
    auto e = makeRecord (root, "My Song", "mix-e", "Drums Only");
    library.store (4, { d, e });
    CHECK (library.size() == 3);
    CHECK (d.dropFile.deleteFile());
    CHECK (e.dropFile.deleteFile());
    rows = library.get (4, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (rows[0].recipe.id == "mix-a" && rows[1].recipe.id == "mix-d" && rows[2].recipe.id == "mix-e");
    CHECK (rows[1].dropFile.existsAsFile() && rows[1].dropFile.loadFileAsString() == "cached-mix-d");
    CHECK (rows[2].dropFile.existsAsFile() && rows[2].dropFile.loadFileAsString() == "cached-mix-e");
    CHECK (notice == "Recreated drag files for \"Vocals Only\", \"Drums Only\".");
    CHECK (a.dropFile.existsAsFile() && a.cachedFile.existsAsFile());
    CHECK (b.cachedFile.getParentDirectory().isDirectory()); // pruned records' folders are not touched by get()
    CHECK (c.cachedFile.getParentDirectory().isDirectory());

    rows = library.get (4, "My Song", &notice);
    CHECK (rows.size() == 3);
    CHECK (notice.isEmpty());

    root.deleteRecursively();
}

// A repair that cannot write the drop folder keeps the row (its cached WAV is
// still usable), reports why it is not draggable, and does not hide or prune
// any other record. Every notice kind can appear together in one read.
void testRepairFailureKeepsCachedRecordAndNoticeOrder()
{
    const auto root = makeRoot ("repair-failure");
    RenderedMixdownLibrary library;

    auto gone = makeRecord (root, "My Song", "mix-gone", "Gone Mix");
    CHECK (gone.dropFile.deleteFile());
    CHECK (gone.cachedFile.deleteFile());

    // Cached WAV exists, but a plain file blocks the drop directory path.
    auto cachedOnly = makeRecord (root, "My Song", "mix-kept", "Kept Mix");
    const auto blockedDropDirectory = root.getChildFile ("blocked-drop");
    CHECK (blockedDropDirectory.replaceWithText ("not a directory"));
    cachedOnly.dropFile = blockedDropDirectory.getChildFile ("My Song - Kept Mix.wav");
    CHECK (cachedOnly.cachedFile.existsAsFile());
    CHECK (! cachedOnly.dropFile.existsAsFile());

    // A third record whose drop link is missing and can be repaired.
    auto restorable = makeRecord (root, "My Song", "mix-repair", "Repair Mix");
    CHECK (restorable.dropFile.deleteFile());

    library.store (5, { gone, cachedOnly, restorable });
    juce::String notice;
    auto rows = library.get (5, "My Song", &notice);
    CHECK (rows.size() == 2);
    CHECK (rows[0].recipe.id == "mix-kept");
    CHECK (rows[1].recipe.id == "mix-repair");
    CHECK (rows[0].dropFile == cachedOnly.dropFile);
    CHECK (! rows[0].dropFile.existsAsFile());
    CHECK (rows[0].cachedFile.existsAsFile());
    CHECK (rows[1].dropFile.existsAsFile());
    CHECK (rows[1].dropFile.loadFileAsString() == "cached-mix-repair");
    CHECK (notice == "Saved mix \"Gone Mix\" was removed because its cached and drag files are both missing. Recreated drag file for \"Repair Mix\". Could not recreate the drag file for \"Kept Mix\"; export the mix again to restore dragging.");
    CHECK (! cachedOnly.dropFile.existsAsFile());
    CHECK (cachedOnly.cachedFile.existsAsFile());

    // The cached-only row is listed and reported again next time; the pruned
    // row and the successful repair are not repeated.
    rows = library.get (5, "My Song", &notice);
    CHECK (rows.size() == 2);
    CHECK (rows[0].recipe.id == "mix-kept" && rows[1].recipe.id == "mix-repair");
    CHECK (notice == "Could not recreate the drag file for \"Kept Mix\"; export the mix again to restore dragging.");
    CHECK (restorable.dropFile.existsAsFile());

    // Removing the unrepaired row still deletes its cached file even though
    // the drop file was never there; the other READY row is untouched.
    CHECK (library.remove (5, "My Song", "mix-kept"));
    CHECK (! cachedOnly.cachedFile.existsAsFile());
    CHECK (! cachedOnly.cachedFile.getParentDirectory().exists());
    CHECK (library.size() == 1);
    rows = library.get (5, "My Song", &notice);
    CHECK (rows.size() == 1);
    CHECK (rows[0].recipe.id == "mix-repair");
    CHECK (notice.isEmpty());
    CHECK (restorable.dropFile.existsAsFile() && restorable.cachedFile.existsAsFile());

    root.deleteRecursively();
}

// Records without a recorded drop path fall back to <job>/drop derived from
// the canonical <job>/exports/<id>/ layout. A cache outside that layout, or a
// missing drop path with nowhere to recreate it, is retained but reported as
// not repairable.
void testMissingDropPathDerivationAndFallback()
{
    const auto root = makeRoot ("derive-drop");
    RenderedMixdownLibrary library;
    auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
    CHECK (a.dropFile.deleteFile()); // the drop link is gone
    auto legacy = a;
    legacy.dropFile = juce::File(); // no drop path recorded on the record
    library.store (2, { legacy });

    juce::String notice;
    auto rows = library.get (2, "My Song", &notice);
    CHECK (rows.size() == 1);
    const auto expectedDrop = root.getChildFile ("drop").getChildFile ("My Song - Drumless.wav");
    CHECK (rows[0].dropFile == expectedDrop);
    CHECK (expectedDrop.existsAsFile());
    CHECK (expectedDrop.loadFileAsString() == "cached-mix-a");
    CHECK (notice == "Recreated drag file for \"Drumless\".");

    // No drop path and a cached WAV outside exports/<recipe id>/: there is
    // nowhere to derive <job>/drop from, so the repair fails but the row stays.
    auto loose = makeRecord (root, "My Song", "mix-loose", "Loose Mix");
    CHECK (loose.dropFile.deleteFile());
    loose.dropFile = juce::File();
    loose.cachedFile = root.getChildFile ("loose-cache.wav");
    CHECK (loose.cachedFile.replaceWithText ("cached-mix-loose"));
    const auto rootSibling = root.getChildFile ("keep-me.txt");
    CHECK (rootSibling.replaceWithText ("keep job sibling"));
    library.store (2, { loose });
    rows = library.get (2, "My Song", &notice);
    CHECK (rows.size() == 2);
    CHECK (rows[0].recipe.id == "mix-a" && rows[1].recipe.id == "mix-loose");
    CHECK (rows[1].dropFile == juce::File());
    CHECK (rows[1].cachedFile.existsAsFile());
    CHECK (notice == "Could not recreate the drag file for \"Loose Mix\"; export the mix again to restore dragging.");
    CHECK (root.getChildFile ("loose-cache.wav").existsAsFile());

    // Removing the loose record deletes only its cached WAV, never the job
    // root it happens to live in or unrelated files beside it.
    CHECK (library.remove (2, "My Song", "mix-loose"));
    CHECK (! loose.cachedFile.existsAsFile());
    CHECK (root.isDirectory());
    CHECK (rootSibling.loadFileAsString() == "keep job sibling");
    CHECK (root.getChildFile ("drop").isDirectory());
    CHECK (root.getChildFile ("exports").isDirectory());
    CHECK (library.size() == 1);
    rows = library.get (2, "My Song", &notice);
    CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-a");
    CHECK (notice.isEmpty());
    CHECK (expectedDrop.existsAsFile());

    root.deleteRecursively();
}

// Generations only move forward: a new cache supersedes old rows silently,
// stale reads and stores leave newer rows alone, and stale/newer removes never
// delete the old generation's files.
void testGenerationSupersession()
{
    const auto root = makeRoot ("generation");
    RenderedMixdownLibrary library;
    auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
    auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
    auto c = makeRecord (root, "My Song", "mix-c", "Instrumental");
    juce::String notice = "stale notice";
    auto rows = library.get (0, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (notice.isEmpty());

    library.store (7, { a, b });
    rows = library.get (7, "My Song", &notice);
    CHECK (rows.size() == 2);
    CHECK (notice.isEmpty());

    // A new cache generation supersedes old READY rows silently, leaving the
    // old files on disk for the job-folder lifecycle.
    notice = "stale notice";
    rows = library.get (8, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (notice.isEmpty());
    CHECK (library.empty());
    CHECK (a.dropFile.existsAsFile() && a.cachedFile.existsAsFile());
    CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());

    // Store for the new generation; stale reads/stores do not disturb it.
    library.store (8, { b });
    rows = library.get (8, "My Song", &notice);
    CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
    CHECK (notice.isEmpty());

    notice = "stale notice";
    rows = library.get (7, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (notice.isEmpty());
    rows = library.get (8, "My Song", &notice);
    CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
    CHECK (notice.isEmpty());
    CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());

    library.store (7, { a, c });
    rows = library.get (8, "My Song", &notice);
    CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
    CHECK (notice.isEmpty());

    // A forward store resets the library and keeps only the new generation.
    library.store (9, { a, c });
    CHECK (library.size() == 2);
    rows = library.get (8, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (notice.isEmpty());
    rows = library.get (9, "My Song", &notice);
    CHECK (rows.size() == 2);
    CHECK (rows[0].recipe.id == "mix-a" && rows[1].recipe.id == "mix-c");
    CHECK (notice.isEmpty());

    // A missing file in a superseded generation is dropped silently, not
    // reported as a removed saved mix.
    CHECK (a.dropFile.deleteFile());
    CHECK (a.cachedFile.deleteFile());
    rows = library.get (10, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (notice.isEmpty());

    // A stale remove (older generation) does not touch newer records.
    library.store (10, { b });
    rows = library.get (10, "My Song", &notice);
    CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
    CHECK (! library.remove (9, "My Song", "mix-b"));
    CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
    rows = library.get (10, "My Song", &notice);
    CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
    CHECK (notice.isEmpty());

    // remove for a newer generation supersedes old records but leaves their
    // files for the old job folder.
    CHECK (! library.remove (11, "My Song", "mix-b"));
    CHECK (library.empty());
    CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
    rows = library.get (10, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (notice.isEmpty());
    rows = library.get (11, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (notice.isEmpty());

    root.deleteRecursively();
}

// remove() deletes only the target record's cached and drop WAVs, whether both
// are present or only one remains, and never touches other READY rows,
// unrelated files, shared links or the job root.
void testRemoveOnlyTargetFiles()
{
    // 1. Normal removal: only the target record's files (and its now-empty
    // dedicated cache folder) are deleted; the sibling record stays READY.
    {
        const auto root = makeRoot ("remove-basic");
        RenderedMixdownLibrary library;
        auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
        auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
        library.store (5, { a, b });
        juce::String notice;
        auto rows = library.get (5, "My Song", &notice);
        CHECK (rows.size() == 2);

        CHECK (library.remove (5, "My Song", "mix-a"));
        CHECK (! a.dropFile.existsAsFile());
        CHECK (! a.cachedFile.existsAsFile());
        CHECK (! a.cachedFile.getParentDirectory().exists());
        CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
        CHECK (b.cachedFile.getParentDirectory().isDirectory());
        CHECK (b.cachedFile.loadFileAsString() == "cached-mix-b");
        CHECK (! library.remove (5, "My Song", "mix-a"));
        CHECK (! library.remove (5, "My Song", "mix-unknown"));
        CHECK (library.size() == 1);
        rows = library.get (5, "My Song", &notice);
        CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
        CHECK (notice.isEmpty());
        CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
        root.deleteRecursively();
    }

    // 2. Removal when only the cached file is missing: the drop link is still
    // deleted and the other READY row stays untouched.
    {
        const auto root = makeRoot ("remove-no-cached");
        RenderedMixdownLibrary library;
        auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
        auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
        library.store (5, { a, b });
        CHECK (a.cachedFile.deleteFile());
        CHECK (library.get (5, "My Song").size() == 2); // drop-only record is usable
        CHECK (library.remove (5, "My Song", "mix-a"));
        CHECK (! a.dropFile.existsAsFile());
        CHECK (! a.cachedFile.existsAsFile());
        CHECK (! a.cachedFile.getParentDirectory().exists());
        CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
        CHECK (library.size() == 1);
        auto rows = library.get (5, "My Song");
        CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
        root.deleteRecursively();
    }

    // 3. Removal when only the drop link is missing: the cached file is still
    // deleted and remove() does not recreate the link as a side effect.
    {
        const auto root = makeRoot ("remove-no-drop");
        RenderedMixdownLibrary library;
        auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
        auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
        library.store (5, { a, b });
        CHECK (a.dropFile.deleteFile());
        CHECK (library.remove (5, "My Song", "mix-a"));
        CHECK (! a.dropFile.existsAsFile());
        CHECK (! a.cachedFile.existsAsFile());
        CHECK (! a.cachedFile.getParentDirectory().exists());
        CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
        CHECK (library.size() == 1);
        auto rows = library.get (5, "My Song");
        CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
        root.deleteRecursively();
    }

    // 4. Removal when both files are already gone still forgets the stored
    // record and is idempotent; the other READY row is untouched.
    {
        const auto root = makeRoot ("remove-both-gone");
        RenderedMixdownLibrary library;
        auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
        auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
        library.store (5, { a, b });
        CHECK (a.dropFile.deleteFile());
        CHECK (a.cachedFile.deleteFile());
        CHECK (library.remove (5, "My Song", "mix-a"));
        CHECK (! library.remove (5, "My Song", "mix-a"));
        CHECK (library.size() == 1);
        auto rows = library.get (5, "My Song");
        CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
        CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
        root.deleteRecursively();
    }

    // 5. Unrelated files in the target's drop folder, recipe cache folder and
    // job root are not deleted; only the record's own two WAVs are.
    {
        const auto root = makeRoot ("remove-unrelated");
        RenderedMixdownLibrary library;
        auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
        auto b = makeRecord (root, "My Song", "mix-b", "Bassless");
        library.store (5, { a, b });
        const auto unrelatedCached = a.cachedFile.getParentDirectory().getChildFile ("notes.txt");
        const auto unrelatedDrop = root.getChildFile ("drop").getChildFile ("My Song - Drumless.txt");
        const auto unrelatedRoot = root.getChildFile ("keep-me.txt");
        CHECK (unrelatedCached.replaceWithText ("keep cached sibling"));
        CHECK (unrelatedDrop.replaceWithText ("keep drop sibling"));
        CHECK (unrelatedRoot.replaceWithText ("keep job sibling"));
        CHECK (library.remove (5, "My Song", "mix-a"));
        CHECK (! a.dropFile.existsAsFile());
        CHECK (! a.cachedFile.existsAsFile());
        CHECK (a.cachedFile.getParentDirectory().isDirectory());
        CHECK (unrelatedCached.loadFileAsString() == "keep cached sibling");
        CHECK (unrelatedDrop.loadFileAsString() == "keep drop sibling");
        CHECK (unrelatedRoot.loadFileAsString() == "keep job sibling");
        CHECK (b.dropFile.existsAsFile() && b.cachedFile.existsAsFile());
        auto rows = library.get (5, "My Song");
        CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
        root.deleteRecursively();
    }

    // 6. A friendly-named drop file shared with another stored record is not
    // deleted while that record still references it, and is deleted once the
    // last referencing record is removed.
    {
        const auto root = makeRoot ("remove-shared");
        RenderedMixdownLibrary library;
        auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
        auto b = makeRecord (root, "My Song", "mix-b", "Drumless"); // same friendly drop name
        CHECK (a.dropFile == b.dropFile);
        library.store (5, { a, b });
        CHECK (library.remove (5, "My Song", "mix-a"));
        CHECK (! a.cachedFile.existsAsFile());
        CHECK (! a.cachedFile.getParentDirectory().exists());
        CHECK (a.dropFile.existsAsFile()); // still referenced by B
        CHECK (b.cachedFile.existsAsFile());
        CHECK (library.size() == 1);
        auto rows = library.get (5, "My Song");
        CHECK (rows.size() == 1 && rows[0].recipe.id == "mix-b");
        CHECK (rows[0].dropFile.existsAsFile());
        CHECK (rows[0].dropFile.loadFileAsString() == "drop-mix-b");
        CHECK (library.remove (5, "My Song", "mix-b"));
        CHECK (! a.dropFile.existsAsFile());
        CHECK (! b.cachedFile.existsAsFile());
        CHECK (library.empty());
        root.deleteRecursively();
    }
}

// Records whose files vanished without ever being stored as usable rows, and
// the recipe-id fallback in notices.
void testEmptyPathsPrunedWithFallbackName()
{
    const auto root = makeRoot ("empty");
    RenderedMixdownLibrary library;
    RenderedMixdown ghost;
    ghost.recipe.id = "ghost-mix"; // no name, no files
    library.store (1, { ghost });
    CHECK (library.size() == 1);
    juce::String notice;
    auto rows = library.get (1, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (library.empty());
    CHECK (notice == "Saved mix \"ghost-mix\" was removed because its cached and drag files are both missing.");

    // A non-empty mix name is preferred over the id.
    RenderedMixdown named = ghost;
    named.recipe.id = "mix-named";
    named.recipe.name = "Named Mix";
    library.store (1, { named });
    rows = library.get (1, "My Song", &notice);
    CHECK (rows.empty());
    CHECK (notice == "Saved mix \"Named Mix\" was removed because its cached and drag files are both missing.");

    // A record with only a drop file is still usable; with only a cached file
    // it is kept (and reported only if its drag link cannot be recreated).
    auto a = makeRecord (root, "My Song", "mix-a", "Drumless");
    CHECK (a.cachedFile.deleteFile());
    RenderedMixdown dropOnly = a;
    dropOnly.recipe.id = "mix-drop-only";
    dropOnly.recipe.name = "Drop Only";
    library.store (1, { dropOnly });
    rows = library.get (1, "My Song", &notice);
    CHECK (rows.size() == 1);
    CHECK (rows[0].recipe.id == "mix-drop-only");
    CHECK (rows[0].dropFile.existsAsFile());
    CHECK (notice.isEmpty());

    root.deleteRecursively();
}

int runTest (const char* name, void (*test)())
{
    const auto before = failures;
    test();
    return failures == before ? 0 : 1;
}
}

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInit;
    int failedTests = 0;
    failedTests += runTest ("multiple records and replacement", testMultipleRecordsAndReplacement);
    failedTests += runTest ("partial repair and partial missing", testPartialRepairAndPartialMissing);
    failedTests += runTest ("multiple pruned and repaired notices", testMultiplePrunedAndMultipleRepairedNotices);
    failedTests += runTest ("repair failure and notice order", testRepairFailureKeepsCachedRecordAndNoticeOrder);
    failedTests += runTest ("missing drop path derivation", testMissingDropPathDerivationAndFallback);
    failedTests += runTest ("generation supersession", testGenerationSupersession);
    failedTests += runTest ("remove only target files", testRemoveOnlyTargetFiles);
    failedTests += runTest ("empty paths and fallback names", testEmptyPathsPrunedWithFallbackName);

    if (failures == 0)
        std::printf ("All rendered mixdown library tests passed.\n");
    else
        std::fprintf (stderr, "%d rendered mixdown library check(s) failed across %d test case(s).\n",
                      failures, failedTests);
    (void) checks;
    return failures == 0 ? 0 : 1;
}
