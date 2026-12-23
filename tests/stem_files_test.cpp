// Native unit tests for drag-ready stem files. Built only when
// -DSTEMLINE_BUILD_TESTS=ON; no model weights or GPU are required.

#include "Engine/StemFiles.h"

#include <juce_core/juce_core.h>

#include <cstdio>

#if JUCE_MAC || JUCE_LINUX
 #include <sys/stat.h>
#endif

using namespace stemline::stemfiles;

namespace
{
int failures = 0;

#define CHECK(condition)                                                                                    \
    do                                                                                                      \
    {                                                                                                       \
        if (! (condition))                                                                                  \
        {                                                                                                   \
            std::fprintf (stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);                     \
            ++failures;                                                                                     \
        }                                                                                                   \
    } while (false)

void testDisplayNames()
{
    CHECK (safeFileComponent ("  My Song (mix) - v2  ", "Clip") == "My Song (mix) - v2");
    CHECK (safeFileComponent ("a/b:c*d?e\"f<g>h|i", "Clip") == "abcdefghi");
    CHECK (safeFileComponent ("   ", "Clip") == "Clip");

    CHECK (stemWavFileName ("My Song.wav", "Vocals") == "My Song - Vocals.wav");
    CHECK (stemWavFileName ("/tmp/My:Song.wav", "Lead/Vox") == "MySong - LeadVox.wav");
    CHECK (stemWavFileName ("", "") == "Clip - Stem.wav");
}

void testDropFileUsesFriendlyNameAndRefreshesContent()
{
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-stem-files-test-" + juce::Uuid().toString());
    const auto stemsDir = root.getChildFile ("stems");
    const auto dropDir = root.getChildFile ("drop");
    CHECK (stemsDir.createDirectory());
    const auto source = stemsDir.getChildFile ("vocals.wav");
    CHECK (source.replaceWithText ("first cached version", false, false, "\n"));

    juce::File dropFile;
    juce::String error;
    CHECK (prepareStemDropFile (source, dropDir, "My Song.wav", "Vocals", dropFile, error));
    CHECK (error.isEmpty());
    CHECK (dropFile == dropDir.getChildFile ("My Song - Vocals.wav"));
    CHECK (dropFile.existsAsFile());
    CHECK (dropFile.isAChildOf (dropDir));
    CHECK (dropFile.loadFileAsString().trim() == "first cached version");

#if JUCE_MAC || JUCE_LINUX
    struct stat sourceStat
    {
    };
    struct stat dropStat
    {
    };
    CHECK (::stat (source.getFullPathName().toRawUTF8(), &sourceStat) == 0);
    CHECK (::stat (dropFile.getFullPathName().toRawUTF8(), &dropStat) == 0);
    CHECK (sourceStat.st_dev == dropStat.st_dev);
    CHECK (sourceStat.st_ino == dropStat.st_ino);
    CHECK (sourceStat.st_size == dropStat.st_size);
#endif

    // An ensemble re-blend replaces the cached WAV. The next drag must expose
    // the new audio under the same friendly name, not a stale hard link.
    CHECK (source.deleteFile());
    CHECK (source.replaceWithText ("second cached version", false, false, "\n"));
    CHECK (prepareStemDropFile (source, dropDir, "My Song.wav", "Vocals", dropFile, error));
    CHECK (dropFile.loadFileAsString().trim() == "second cached version");
#if JUCE_MAC || JUCE_LINUX
    CHECK (::stat (source.getFullPathName().toRawUTF8(), &sourceStat) == 0);
    CHECK (::stat (dropFile.getFullPathName().toRawUTF8(), &dropStat) == 0);
    CHECK (sourceStat.st_ino == dropStat.st_ino);
#endif

    // Missing cache entries fail clearly and never return a partial file path.
    const auto missing = stemsDir.getChildFile ("drums.wav");
    juce::File missingDrop;
    error.clear();
    CHECK (! prepareStemDropFile (missing, dropDir, "My Song.wav", "Drums", missingDrop, error));
    CHECK (! missingDrop.existsAsFile());
    CHECK (error.contains ("missing"));

    // Dragging with move (Finder to Desktop or another folder) moves the
    // friendly-named hard link away. The cached WAV must stay intact and the
    // next drag must recreate the drop link with the same audio.
    const auto movedDir = root.getChildFile ("Desktop");
    CHECK (movedDir.createDirectory());
    CHECK (dropFile.moveFileTo (movedDir.getChildFile (dropFile.getFileName())));
    CHECK (! dropFile.existsAsFile());
    CHECK (source.existsAsFile());
    error.clear();
    CHECK (prepareStemDropFile (source, dropDir, "My Song.wav", "Vocals", dropFile, error));
    CHECK (error.isEmpty());
    CHECK (dropFile.existsAsFile());
    CHECK (dropFile.loadFileAsString().trim() == "second cached version");
    CHECK (movedDir.getChildFile (dropFile.getFileName()).existsAsFile());
    CHECK (movedDir.getChildFile (dropFile.getFileName()).loadFileAsString().trim() == "second cached version");
#if JUCE_MAC || JUCE_LINUX
    CHECK (::stat (source.getFullPathName().toRawUTF8(), &sourceStat) == 0);
    CHECK (::stat (dropFile.getFullPathName().toRawUTF8(), &dropStat) == 0);
    CHECK (sourceStat.st_dev == dropStat.st_dev);
    CHECK (sourceStat.st_ino == dropStat.st_ino);
#endif

    root.deleteRecursively();
}
} // namespace

int main()
{
    testDisplayNames();
    testDropFileUsesFriendlyNameAndRefreshesContent();
    if (failures == 0)
        std::printf ("All stem file tests passed.\n");
    else
        std::fprintf (stderr, "%d stem file check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
